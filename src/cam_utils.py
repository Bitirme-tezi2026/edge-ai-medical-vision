"""Grad-CAM çekirdeği ve anatomik zon eşlemesi (API ve değerlendirme betikleri ortak kullanır).

torch yalnızca Grad-CAM hesaplayan fonksiyonların içinde import edilir; zon eşlemesi yalnızca
NumPy/OpenCV kullanır.
"""
import os
from typing import Optional

import cv2
import numpy as np

CAM_HIGH_ACTIVATION = 0.60      # Yüksek aktivasyon maskesi eşiği (normalize CAM)
MIN_COMPONENT_FRACTION = 0.005  # Görüntü alanının %0.5'inden küçük bileşenler gürültü sayılır
MAX_REGIONS = 2

LATERAL_REGION_TEXT = "lateral görüntü, zon eşlemesi uygulanmaz"
NO_FOCUS_REGION_TEXT = "belirgin lokalize yüksek aktivasyon odağı saptanmadı (yaygın düşük aktivasyon)"


# ----------------- GÖRÜNÜM (FRONTAL / LATERAL) ----------------- #

def infer_view(filename: Optional[str], explicit: Optional[str] = None) -> str:
    """Görünümü belirler: açık parametre > dosya adı (CheXpert: view1_frontal.jpg / view2_lateral.jpg) > frontal."""
    if explicit:
        return explicit.lower()
    if filename and "lateral" in os.path.basename(filename).lower():
        return "lateral"
    return "frontal"


# ----------------- ZON EŞLEMESİ ----------------- #

def _horizontal(cx: float) -> str:
    if cx < 0.38:
        return "sağ hemitoraks (radyolojik sağ)"
    if cx > 0.62:
        return "sol hemitoraks (radyolojik sol)"
    return "merkezi mediastinal/kardiyak bölge"


def _side(cx: float) -> str:
    return "sag" if cx < 0.38 else ("sol" if cx > 0.62 else "merkez")


def _vertical(cy: float) -> str:
    if cy < 0.35:
        return "üst zon (apikal)"
    if cy > 0.65:
        return "alt zon (bazal)"
    return "orta zon (hiler)"


def describe_cam_region(cam_resized: np.ndarray, view: str = "frontal") -> str:
    """Normalize CAM'den deterministik anatomik zon metni üretir.

    Frontal (PA/AP) görüntüde görüntünün solu hastanın sağıdır. Lateral görüntüde sağ/sol eşlemesi
    anlamsız olduğundan sabit bir metin döner. Yüksek aktivasyon maskesi bağlı bileşenlere ayrılır;
    en büyük en fazla 2 bölge raporlanır ve bölgeler karşı hemitorakslardaysa "bilateral" denir
    (tek ağırlık merkezi iki taraflı odağı yanlışlıkla mediastene ortalamasın diye).
    """
    if view == "lateral":
        return LATERAL_REGION_TEXT

    h, w = cam_resized.shape[:2]
    mask = (cam_resized >= CAM_HIGH_ACTIVATION).astype(np.uint8)
    if not mask.any():
        return NO_FOCUS_REGION_TEXT

    coverage = round(float(mask.mean()) * 100.0, 1)
    n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = [
        (int(stats[i, cv2.CC_STAT_AREA]), float(centroids[i][0]) / w, float(centroids[i][1]) / h)
        for i in range(1, n_labels)
    ]
    min_area = max(1.0, MIN_COMPONENT_FRACTION * h * w)
    kept = [c for c in components if c[0] >= min_area] or [max(components)]
    kept = sorted(kept, key=lambda c: (-c[0], c[1]))[:MAX_REGIONS]

    suffix = f"(yüksek aktivasyon alanı: %{coverage})"
    if len(kept) == 1:
        _, cx, cy = kept[0]
        return f"{_horizontal(cx)}, {_vertical(cy)} {suffix}"

    kept = sorted(kept, key=lambda c: c[1])  # radyolojik sağdan sola deterministik sıra
    zones = [f"{_horizontal(cx)}, {_vertical(cy)}" for _, cx, cy in kept]
    if {_side(c[1]) for c in kept} == {"sag", "sol"}:
        return f"bilateral: {zones[0]}; {zones[1]} {suffix}"
    return f"{zones[0]}; {zones[1]} {suffix}"


# ----------------- GRAD-CAM ÇEKİRDEĞİ ----------------- #

def attach_gradcam_hook(model) -> dict:
    """densenet.features.norm5 çıktısına aktivasyon + gradyan kancası takar."""
    hook_data = {"activations": None, "gradients": None}

    def _forward_hook(module, inputs, output):
        # torch.no_grad() altındaki ileri geçişlerde (ör. yalnızca olasılık hesabı) gradyan kancası takılamaz
        if not output.requires_grad:
            return
        hook_data["activations"] = output
        output.register_hook(lambda g: hook_data.update({"gradients": g}))

    model.densenet.features.norm5.register_forward_hook(_forward_hook)
    return hook_data


def gradcam_map(model, hook_data: dict, input_tensor, target_class_idx: int) -> np.ndarray:
    """Normalize (0-1) Grad-CAM haritası döndürür (DenseNet-121 için 7x7).

    Bellek (RPi 4 2GB): aktivasyon/gradyan tensörleri ve hesaplama grafiği bir sonraki isteğe kadar
    tutulmaz.
    """
    import torch

    model.zero_grad(set_to_none=True)
    output = model(input_tensor)
    output[0, target_class_idx].backward()

    gradients = hook_data["gradients"]
    activations = hook_data["activations"]
    weights = torch.mean(gradients, dim=[2, 3], keepdim=True)
    cam = torch.clamp(torch.sum(weights * activations, dim=1).squeeze(), min=0)
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    cam_np = cam.detach().cpu().numpy()

    hook_data["activations"] = None
    hook_data["gradients"] = None
    del output, gradients, activations, weights, cam
    model.zero_grad(set_to_none=True)
    return cam_np


def load_cam_model(checkpoint_path: str, device):
    """Grad-CAM için PyTorch modelini yükler.

    *_full.pth  -> yapısal budanmış, bütün olarak pickle'lanmış model (torch_pruning kurulu olmalı)
    diğer .pth  -> CheXpertDenseNet121 state_dict (baseline veya unstructured)
    """
    import torch
    from src.model import CheXpertDenseNet121

    if checkpoint_path.endswith("_full.pth"):
        model = torch.load(checkpoint_path, map_location=device, weights_only=False)
    else:
        model = CheXpertDenseNet121(num_classes=14, pretrained=False)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    return model.to(device).eval()


def matching_cam_checkpoint(onnx_path: str, baseline_checkpoint: str) -> str:
    """Sunulan ONNX modeliyle eşleşen .pth yolunu döndürür (yoksa baseline).

    weights/structured_60.onnx  -> weights/structured_60_full.pth
    weights/unstructured_40.onnx -> weights/unstructured_40.pth
    weights/baseline_densenet121.onnx -> baseline_checkpoint
    """
    stem = os.path.splitext(os.path.basename(onnx_path))[0]
    folder = os.path.dirname(onnx_path)
    for candidate in (os.path.join(folder, f"{stem}_full.pth"), os.path.join(folder, f"{stem}.pth")):
        if stem.startswith(("structured_", "unstructured_")) and os.path.exists(candidate):
            return candidate
    return baseline_checkpoint
