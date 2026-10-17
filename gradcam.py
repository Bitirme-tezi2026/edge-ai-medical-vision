import os
import argparse
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# Projendeki modüller
from src.model import CheXpertDenseNet121
from src.dataset import CHEXPERT_14_CLASSES


class GradCAM:
    """DenseNet-121 için inplace çakışması yaşamadan gradyan toplayan sınıf."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Hook tanımları - inplace hatasını önlemek için clone() kullanıyoruz
        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        # Inplace modifikasyonlardan etkilenmemesi için clone() alıyoruz
        self.activations = output.clone()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].clone()

    def generate_heatmap(self, input_tensor, target_class_idx):
        self.model.zero_grad()

        # İleri besleme
        output = self.model(input_tensor)

        # Hedef sınıfın skoru üzerinden geriye yayılım
        target_score = output[0, target_class_idx]
        target_score.backward(retain_graph=True)

        # Gradyanların kanal bazlı ağırlıkları (Global Average Pooling)
        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)

        # Ağırlıklandırılmış aktivasyon toplamı
        cam = torch.sum(weights * self.activations, dim=1).squeeze()

        # ReLU: Yalnızca pozitif katkı yapan öznitelikler
        cam = torch.clamp(cam, min=0)

        # 0 - 1 normalizasyonu
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        return cam.detach().cpu().numpy()


def overlay_cam_on_image(image_path, cam_mask, output_path="gradcam_result.jpg", alpha=0.5):
    """Isı haritasını orijinal röntgenin üzerine bindirir."""
    original_img = cv2.imread(image_path)
    if original_img is None:
        raise FileNotFoundError(f"Görsel açılamadı: {image_path}")

    height, width, _ = original_img.shape

    # CAM maskesini orijinal boyutlara büyüt
    cam_resized = cv2.resize(cam_mask, (width, height))
    heatmap = np.uint8(255 * cam_resized)

    # JET colormap: yüksek odak kırmızı, düşük odak mavi
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Bindirme (Overlay)
    overlay = cv2.addWeighted(heatmap_colored, alpha, original_img, 1 - alpha, 0)
    cv2.imwrite(output_path, overlay)
    print(f"[*] Grad-CAM çıktısı kaydedildi: {output_path}")


def run_gradcam(image_path, target_class_name="Support Devices", checkpoint_path="checkpoints/best_densenet121.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if target_class_name not in CHEXPERT_14_CLASSES:
        raise ValueError(f"Geçersiz sınıf: {target_class_name}. Mevcut sınıflar: {CHEXPERT_14_CLASSES}")

    class_idx = CHEXPERT_14_CLASSES.index(target_class_name)

    # 1. Model Kurulumu
    model = CheXpertDenseNet121(num_classes=14, pretrained=False)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # DenseNet-121'de inplace hatası vermeyen en güvenli son evrişim bloğu: denseblock4
    target_layer = model.densenet.features.denseblock4

    # 2. Görsel Hazırlığı
    pil_img = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(pil_img).unsqueeze(0).to(device)

    # 3. Grad-CAM Çalıştırma
    grad_cam = GradCAM(model, target_layer)
    cam_mask = grad_cam.generate_heatmap(input_tensor, class_idx)

    # 4. Kaydetme
    output_filename = f"gradcam_{target_class_name.replace(' ', '_')}.jpg"
    overlay_cam_on_image(image_path, cam_mask, output_path=output_filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DenseNet-121 Grad-CAM")
    parser.add_argument("--image", type=str, required=True, help="Röntgen görsel yolu")
    parser.add_argument("--disease", type=str, default="Support Devices", help="Hedef sınıf")
    parser.add_argument("--model", type=str, default="checkpoints/best_densenet121.pth", help="Model checkpoint yolu")

    args = parser.parse_args()
    run_gradcam(args.image, args.disease, args.model)