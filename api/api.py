import io
import base64
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import sys
from pathlib import Path

# Proje ana dizinini Python yoluna ekle (src modüllerini sorunsuz bulması için)
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

# Projendeki modüller
from src.model import CheXpertDenseNet121
from src.dataset import CHEXPERT_14_CLASSES

# Model checkpoint yolu (ana dizine göre dinamik yol)
CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "best_densenet121.pth"

# Evaluate aşamasında belirlediğimiz ideal eşikler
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

CHECKPOINT_PATH = "checkpoints/best_densenet121.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(
    title="CheXpert DenseNet-121 Teşhis ve Grad-CAM API",
    description="Akciğer röntgenleri üzerinden 14 sınıf için patoloji tespiti ve açıklanabilir yapay zeka (Grad-CAM) servisi.",
    version="1.0.0"
)

# Web arayüzlerinden gelecek istekleri kabul etmek için CORS izni
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------- MODEL VE GRAD-CAM HAZIRLIĞI ----------------- #

class GradCAMHook:
    def __init__(self, target_layer):
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]


# Modeli API ayağa kalkarken belleğe yüklüyoruz (Her istekte tekrar yüklememek için)
print(f"[*] Model yükleniyor... Cihaz: {DEVICE}")
model = CheXpertDenseNet121(num_classes=14, pretrained=False)
state_dict = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

# Grad-CAM için hedef katman
target_layer = model.densenet.features.norm5
grad_cam_hook = GradCAMHook(target_layer)

image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def generate_gradcam_overlay(cv2_img, input_tensor, target_class_idx, alpha=0.5):
    """Grad-CAM haritasını üretir ve base64 string olarak döner."""
    model.zero_grad()

    # Giriş tensörünün gradyan takibini aç
    tensor_copy = input_tensor.clone().detach().requires_grad_(True)
    output = model(tensor_copy)
    target_score = output[0, target_class_idx]
    target_score.backward()

    gradients = grad_cam_hook.gradients
    activations = grad_cam_hook.activations

    weights = torch.mean(gradients, dim=[2, 3], keepdim=True)
    cam = torch.sum(weights * activations, dim=1).squeeze()
    cam = torch.clamp(cam, min=0)

    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()

    cam_np = cam.detach().cpu().numpy()
    h, w, _ = cv2_img.shape
    cam_resized = cv2.resize(cam_np, (w, h))
    heatmap = np.uint8(255 * cam_resized)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(heatmap_colored, alpha, cv2_img, 1 - alpha, 0)

    # Diske kaydetmek yerine doğrudan RAM üzerinde JPEG encode edip base64 yapıyoruz
    _, buffer = cv2.imencode(".jpg", overlay)
    base64_str = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{base64_str}"


# ----------------- ENDPOINT TANIMLARI ----------------- #

@app.get("/")
def root():
    return {
        "status": "online",
        "model": "DenseNet-121",
        "device": str(DEVICE),
        "docs": "/docs"
    }


@app.post("/predict")
async def predict_xray(file: UploadFile = File(...), target_disease: str = None):
    # Dosya tipi kontrolü
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Lütfen geçerli bir görsel yükleyin.")

    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        cv2_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        input_tensor = image_transforms(pil_img).unsqueeze(0).to(DEVICE)

        # 1. Model Tahmini
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.sigmoid(outputs).squeeze().cpu().numpy()

        results = {}
        highest_prob_disease = None
        max_p = -1.0

        for idx, (c_name, p) in enumerate(zip(CHEXPERT_14_CLASSES, probs)):
            p_val = float(p)
            th = OPTIMAL_THRESHOLDS.get(c_name, 0.50)
            is_detected = bool(p_val >= th)

            results[c_name] = {
                "probability": round(p_val, 4),
                "percentage": round(p_val * 100, 2),
                "threshold": th,
                "detected": is_detected
            }

            # No Finding dışındaki en yüksek olasılıklı hastalığı Grad-CAM adayı olarak seç
            if c_name != "No Finding" and p_val > max_p:
                max_p = p_val
                highest_prob_disease = c_name

        # 2. Grad-CAM Üretimi
        # Kullanıcı spesifik bir hastalık istediyse onu, yoksa en riskli olanı odak alıyoruz
        cam_disease = target_disease if (target_disease in CHEXPERT_14_CLASSES) else highest_prob_disease
        cam_idx = CHEXPERT_14_CLASSES.index(cam_disease)

        gradcam_base64 = generate_gradcam_overlay(cv2_img, input_tensor, cam_idx)

        return {
            "focus_disease_gradcam": cam_disease,
            "gradcam_image": gradcam_base64,
            "predictions": results
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"İşlem hatası: {str(e)}")