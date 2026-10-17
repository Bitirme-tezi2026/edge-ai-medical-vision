import os
import sys
import argparse
import torch
from PIL import Image
from torchvision import transforms

# Projendeki modüller
from src.model import CheXpertDenseNet121
from src.dataset import CHEXPERT_14_CLASSES

# Az önce evaluate.py ile bulduğumuz en ideal eşik değerleri
# Eğer modelin verdiği olasılık bu eşiği aşarsa pozitif (tespit edildi) sayılır
OPTIMAL_THRESHOLDS = {
    "No Finding": 0.18,
    "Enlarged Cardiomediastinum": 0.10,
    "Cardiomegaly": 0.10,
    "Lung Opacity": 0.34,
    "Lung Lesion": 0.50,
    "Edema": 0.50,
    "Consolidation": 0.10,
    "Pneumonia": 0.10,
    "Atelectasis": 0.30,
    "Pneumothorax": 0.38,
    "Pleural Effusion": 0.50,
    "Pleural Other": 0.50,
    "Fracture": 0.50,
    "Support Devices": 0.30
}


def load_model(checkpoint_path, device):
    """Eğitilmiş DenseNet-121 modelini yükler."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model ağırlık dosyası bulunamadı: {checkpoint_path}")

    model = CheXpertDenseNet121(num_classes=14, pretrained=False)
    # weights_only=True ile güvenli ve uyarısız yükleme
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def preprocess_image(image_path):
    """Tek bir görseli modelin beklediği formata (224x224, normalize) dönüştürür."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Görsel dosyası bulunamadı: {image_path}")

    # Görseli RGB formatında aç (CheXpert gri tonlamalı olsa bile 3 kanal besliyoruz)
    image = Image.open(image_path).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # [3, 224, 224] -> Batch boyutu ekleyerek [1, 3, 224, 224] tensörüne çevir
    tensor_img = transform(image).unsqueeze(0)
    return tensor_img


def predict(image_path, checkpoint_path="checkpoints/best_densenet121.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")
    print(f"İncelenen Röntgen: {image_path}\n")

    # 1. Model ve Görseli Yükle
    model = load_model(checkpoint_path, device)
    input_tensor = preprocess_image(image_path).to(device)

    # 2. Çıkarım (Inference)
    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float16):
            outputs = model(input_tensor)
            probabilities = torch.sigmoid(outputs).squeeze().cpu().numpy()

    # 3. Sonuçları Ekrana Bas
    print("=" * 68)
    print(f"{'Hastalık Sınıfı':<28} | {'Olasılık':<10} | {'Eşik':<8} | {'Durum'}")
    print("=" * 68)

    detected_findings = []

    for class_name, prob in zip(CHEXPERT_14_CLASSES, probabilities):
        th = OPTIMAL_THRESHOLDS.get(class_name, 0.50)
        percentage = prob * 100

        if prob >= th:
            status = "[+] TESPİT EDİLDİ"
            if class_name != "No Finding":
                detected_findings.append((class_name, percentage))
        else:
            status = "[-] Negatif"

        print(f"{class_name:<28} | %{percentage:<9.2f} | {th:<8.2f} | {status}")

    print("=" * 68)

    # 4. Hızlı Teşhis Özeti
    print("\n--- ÖZET TEŞHİS RAPORU ---")
    if detected_findings:
        print("Hastada şüphelenilen bulgular:")
        for finding, pct in detected_findings:
            print(f"  * {finding} (Güven: %{pct:.2f})")
    else:
        print("Herhangi bir patolojik bulguya rastlanmadı (Normal/Temiz).")
    print("--------------------------\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CheXpert DenseNet-121 Röntgen Tahmin Betiği")
    parser.add_argument("--image", type=str, required=True, help="Tahmin yapılacak röntgen görselinin yolu")
    parser.add_argument("--model", type=str, default="checkpoints/best_densenet121.pth", help="Model ağırlık yolu")

    args = parser.parse_args()
    predict(image_path=args.image, checkpoint_path=args.model)