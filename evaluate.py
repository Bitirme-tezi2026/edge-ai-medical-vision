import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import roc_auc_score, f1_score

# train.py içindeki modüllerin birebir aynısı
from src.model import CheXpertDenseNet121
from src.dataset import CheXpertDataset, CHEXPERT_14_CLASSES


def evaluate():
    # 1. Donanım ve Yollar
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan Cihaz: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    VALID_CSV = r"E:\Kaggle-VeriSeti-Tez\valid.csv"
    ROOT_DIR = r"E:\Kaggle-VeriSeti-Tez"
    CHECKPOINT_PATH = os.path.join("checkpoints", "best_densenet121.pth")
    BATCH_SIZE = 32
    NUM_WORKERS = 4

    # 2. Doğrulama Dönüşümü (train.py ile aynı)
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 3. Veri Yükleyici (DataLoader)
    print("Doğrulama veri seti yükleniyor...")
    val_dataset = CheXpertDataset(VALID_CSV, ROOT_DIR, transform=val_transform)
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    # 4. Model Kurulumu ve Ağırlıkların Yüklenmesi
    print("Model kuruluyor ve ağırlıklar yükleniyor...")
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Model dosyası bulunamadı: {CHECKPOINT_PATH}")

    model = CheXpertDenseNet121(num_classes=14, pretrained=False).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True))
    model.eval()

    all_targets = []
    all_probs = []

    # 5. Çıkarım (Inference) Döngüsü
    print("Tahminler toplanıyor...")
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(images)
                probs = torch.sigmoid(outputs)

            all_probs.append(probs.cpu().numpy())
            all_targets.append(targets.numpy())

    all_probs = np.vstack(all_probs)
    all_targets = np.vstack(all_targets)

    # 6. AUROC ve Optimal Eşikli F1-Score Hesabı
    print("\n" + "=" * 80)
    print(f"{'Hastalık Sınıfı':<28} | {'AUROC':<10} | {'En İyi Eşik':<12} | {'Optimal F1':<10}")
    print("=" * 80)

    auc_list = []
    best_f1_list = []
    thresholds_to_test = np.arange(0.1, 0.9, 0.02)  # 0.10'dan 0.90'a kadar tara

    for i, class_name in enumerate(CHEXPERT_14_CLASSES):
        y_true = all_targets[:, i]
        y_pred_prob = all_probs[:, i]

        # AUROC Hesabı
        if len(np.unique(y_true)) > 1:
            auc = roc_auc_score(y_true, y_pred_prob)
            auc_list.append(auc)
            auc_str = f"{auc:.4f}"
        else:
            auc_str = "Tanımsız*"

        # En iyi F1 skorunu veren eşiği bulma
        best_f1 = 0.0
        best_th = 0.5
        for th in thresholds_to_test:
            y_pred_bin = (y_pred_prob >= th).astype(int)
            f1 = f1_score(y_true, y_pred_bin, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_th = th

        best_f1_list.append(best_f1)
        print(f"{class_name:<28} | {auc_str:<10} | {best_th:<12.2f} | {best_f1:<10.4f}")

    mean_auc = np.mean(auc_list) if auc_list else 0.0
    mean_f1 = np.mean(best_f1_list)

    print("=" * 80)
    print(f"{'Ortalama (Mean)':<28} | {mean_auc:<10.4f} | {'-':<12} | {mean_f1:<10.4f}")
    print("=" * 80)


if __name__ == "__main__":
    evaluate()