import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

# Kendi yazdığımız modüller
from src.model import CheXpertDenseNet121
from src.dataset import CheXpertDataset, CHEXPERT_14_CLASSES
from src.paths import resolve_data_root
from src.reproducibility import DEFAULT_SEED, seed_worker, set_seed


def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device):
    """Tek bir eğitim turunu (epoch) yürütür."""
    model.train()
    running_loss = 0.0

    for batch_idx, (images, targets) in enumerate(dataloader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()

        # RTX 3080 Tensor Çekirdeklerini tam güçte kullanmak için AMP (Mixed Precision)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            outputs = model(images)
            loss = criterion(outputs, targets)

        # Gradyanları ölçekleyerek geriye yayılım yap ve ağırlıkları güncelle
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

        if (batch_idx + 1) % 50 == 0:
            print(f"  [Batch {batch_idx + 1}/{len(dataloader)}] Anlık Kayıp: {loss.item():.4f}")

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss


def validate(model, dataloader, criterion, device):
    """Doğrulama kümesinde modelin kaybını ölçer."""
    model.eval()
    running_loss = 0.0

    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(dataloader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(images)
                loss = criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)

    val_loss = running_loss / len(dataloader.dataset)
    return val_loss


def main():
    # 0. Tekrarlanabilirlik: tüm tohumları sabitle (SEED ortam değişkeniyle değiştirilebilir)
    seed = set_seed(int(os.getenv("SEED", DEFAULT_SEED)))
    print(f"Tohum (seed): {seed}")

    # 1. Donanım ve Hiperparametreler
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan Cihaz: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    BATCH_SIZE = 32          # RTX 3080 için ideal boyut
    NUM_EPOCHS = 10           # Tez deneyi için başlangıç turu
    LEARNING_RATE = 1e-4     # 0.0001 (DenseNet transfer learning için standart)
    NUM_WORKERS = 4          # Veri yükleme paralel işlemci sayısı

    # Veri kökü: CHEXPERT_DATA_ROOT ortam değişkeni (yoksa ./data)
    ROOT_DIR = resolve_data_root()
    TRAIN_CSV = os.path.join(ROOT_DIR, "train.csv")
    VALID_CSV = os.path.join(ROOT_DIR, "valid.csv")
    CHECKPOINT_DIR = "checkpoints"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # 2. Görüntü Dönüşümleri (Augmentation & Normalization)
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(7),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 3. Veri Yükleyiciler (DataLoader)
    print("Veri setleri hazırlanıyor...")
    train_dataset = CheXpertDataset(TRAIN_CSV, ROOT_DIR, transform=train_transform)
    val_dataset = CheXpertDataset(VALID_CSV, ROOT_DIR, transform=val_transform)

    # --- DUMAN TESTİ (SMOKE TEST) İÇİN GEÇİCİ BLOK ---
    # Sadece ilk 128 eğitim ve 64 doğrulama görselini alıyoruz:
    #train_dataset = Subset(train_dataset, range(128))
    #val_dataset = Subset(val_dataset, range(64))
    # ------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    # 4. Model, Kayıp Fonksiyonu, Optimizasyon
    print("Model kuruluyor...")
    model = CheXpertDenseNet121(num_classes=14, pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=1)
    scaler = torch.amp.GradScaler('cuda')

    # 5. Eğitim Döngüsü
    best_val_loss = float("inf")
    print("\n--- Eğitim Başlıyor ---")

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss = validate(model, val_loader, criterion, device)

        # Doğrulama kaybına göre öğrenme oranını ayarla
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        elapsed = time.time() - start_time
        print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}] Tamamlandı ({elapsed:.1f} sn)")
        print(f"  Eğitim Kaybı    : {train_loss:.4f}")
        print(f"  Doğrulama Kaybı : {val_loss:.4f}")
        print(f"  Öğrenme Oranı   : {current_lr:.6f}")

        # En başarılı modeli diske kaydet
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(CHECKPOINT_DIR, "best_densenet121.pth")
            torch.save(model.state_dict(), save_path)
            print(f"  [*] Yeni en iyi model kaydedildi -> {save_path}")

    print("\nEğitim tamamlandı.")


if __name__ == "__main__":
    main()