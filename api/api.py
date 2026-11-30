import base64
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.dataset import CHEXPERT_14_CLASSES

DEFAULT_MODEL_PATH = os.getenv("ONNX_MODEL_PATH", str(BASE_DIR / "weights" / "structured_60.onnx"))
THRESHOLDS_PATH = os.getenv("THRESHOLDS_PATH", str(BASE_DIR / "results" / "thresholds.json"))
CHECKPOINT_PATH = os.getenv("PTH_CHECKPOINT_PATH", str(BASE_DIR / "checkpoints" / "best_densenet121.pth"))
LLM_API_URL = os.getenv("LLM_API_URL", "http://localhost:11434/v1/chat/completions")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama3.1:8b")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_thresholds(json_path: str) -> dict[str, float]:
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("thresholds", data)
    return {cls_name: 0.50 for cls_name in CHEXPERT_14_CLASSES}


def create_ort_session(onnx_path: str) -> ort.InferenceSession:
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX model dosyası bulunamadı: {onnx_path}")
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    available = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
    return ort.InferenceSession(onnx_path, providers=providers)


def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    resized = pil_img.resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


def generate_clinical_summary(detected_findings: list[dict], top_findings: list[dict]) -> dict:
    findings_text = ", ".join(
        [f"{item['class']} (olasılık: %{item['percentage']}, eşik: {item['threshold']})" for item in detected_findings]
    ) or "Eşik değerini aşan belirgin patolojik bulgu saptanmadı."

    top_text = ", ".join([f"{item['class']} (%{item['percentage']})" for item in top_findings[:3]])
    prompt = (
        "Sen bir radyoloji klinik karar destek asistanısın. Aşağıdaki akciğer röntgeni yapay zeka "
        "çıktılarını değerlendirerek hekim için 3 maddelik kısa, nesnel ve Türkçe klinik ön özet hazırla. "
        "Kesin tanı koyma, bulguların klinik korelasyon gerektirdiğini belirt.\n\n"
        f"Eşik Üstü Bulgular: {findings_text}\n"
        f"En Yüksek Olasılıklı İlk 3 Sınıf: {top_text}"
    )

    payload = json.dumps({
        "model": LLM_MODEL_NAME,
        "messages": [
            {"role": "system", "content": "Kısa, teknik ve Türkçe klinik özet üreten yardımcı asistansın."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 250,
    }).encode("utf-8")

    req = urllib.request.Request(LLM_API_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        llm_ms = (time.perf_counter() - t0) * 1000.0
        content = body["choices"][0]["message"]["content"].strip()
        return {"status": "ok", "model": LLM_MODEL_NAME, "latency_ms": round(llm_ms, 2), "summary": content}
    except Exception as exc:
        llm_ms = (time.perf_counter() - t0) * 1000.0
        return {"status": "unavailable", "latency_ms": round(llm_ms, 2), "error": str(exc)}


# ----------------- LAZY GRAD-CAM (OPSİYONEL) ----------------- #

_gradcam_state = {"loaded": False, "model": None, "hook": None, "device": None}


def generate_gradcam_optional(pil_img: Image.Image, target_class_idx: int, alpha: float = 0.5) -> Optional[str]:
    if not os.path.exists(CHECKPOINT_PATH):
        return None

    import torch
    from torchvision import transforms
    from src.model import CheXpertDenseNet121

    if not _gradcam_state["loaded"]:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pt_model = CheXpertDenseNet121(num_classes=14, pretrained=False)
        state_dict = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
        pt_model.load_state_dict(state_dict)
        pt_model.to(device).eval()

        hook_data = {"activations": None, "gradients": None}
        target_layer = pt_model.densenet.features.norm5
        target_layer.register_forward_hook(lambda m, i, o: hook_data.update({"activations": o}))
        target_layer.register_full_backward_hook(lambda m, gi, go: hook_data.update({"gradients": go[0]}))

        _gradcam_state.update({"loaded": True, "model": pt_model, "hook": hook_data, "device": device})

    pt_model = _gradcam_state["model"]
    hook_data = _gradcam_state["hook"]
    device = _gradcam_state["device"]

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = tf(pil_img).unsqueeze(0).to(device).requires_grad_(True)
    pt_model.zero_grad()
    output = pt_model(input_tensor)
    output[0, target_class_idx].backward()

    gradients = hook_data["gradients"]
    activations = hook_data["activations"]
    weights = torch.mean(gradients, dim=[2, 3], keepdim=True)
    cam = torch.clamp(torch.sum(weights * activations, dim=1).squeeze(), min=0)
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()

    cv2_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    h, w, _ = cv2_img.shape
    cam_resized = cv2.resize(cam.detach().cpu().numpy(), (w, h))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heatmap_colored, alpha, cv2_img, 1 - alpha, 0)
    _, buffer = cv2.imencode(".jpg", overlay)
    return f"data:image/jpeg;base64,{base64.b64encode(buffer).decode('utf-8')}"


# ----------------- FASTAPI UYGULAMASI ----------------- #

ort_session = create_ort_session(DEFAULT_MODEL_PATH)
ort_input_name = ort_session.get_inputs()[0].name
active_provider = ort_session.get_providers()[0]
OPTIMAL_THRESHOLDS = load_thresholds(THRESHOLDS_PATH)

app = FastAPI(
    title="CheXpert Edge-AI & DGX Spark Clinical Inference API",
    description="ONNX Runtime tabanlı 14 sınıflı akciğer röntgeni patoloji tespiti ve yerel LLM raporlama servisi.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    index_path = BASE_DIR / "api" / "static" / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {
        "status": "online",
        "version": "2.0.0",
        "model": os.path.basename(DEFAULT_MODEL_PATH),
        "provider": active_provider,
        "thresholds_loaded": os.path.exists(THRESHOLDS_PATH),
        "docs": "/docs",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": os.path.basename(DEFAULT_MODEL_PATH),
        "provider": active_provider,
    }


@app.post("/predict")
async def predict_xray(
    file: UploadFile = File(...),
    target_disease: Optional[str] = Query(default=None),
    include_gradcam: bool = Query(default=False, description="Grad-CAM ısı haritası üret (ek gecikme ekler)"),
    generate_report: bool = Query(default=False, description="DGX Spark yerel LLM ile klinik özet üret"),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Lütfen geçerli bir görsel yükleyin.")

    try:
        t_start = time.perf_counter()
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        input_np = preprocess_image(pil_img)
        t_pre = time.perf_counter()

        logits = ort_session.run(None, {ort_input_name: input_np})[0]
        t_inf = time.perf_counter()

        probs = 1.0 / (1.0 + np.exp(-logits[0]))
        results = {}
        detected_findings = []
        ranked_findings = []

        for c_name, p in zip(CHEXPERT_14_CLASSES, probs):
            p_val = float(p)
            th = float(OPTIMAL_THRESHOLDS.get(c_name, 0.50))
            is_detected = bool(p_val >= th)
            entry = {
                "probability": round(p_val, 4),
                "percentage": round(p_val * 100, 2),
                "threshold": th,
                "detected": is_detected,
            }
            results[c_name] = entry
            if c_name != "No Finding":
                ranked_findings.append({"class": c_name, **entry})
                if is_detected:
                    detected_findings.append({"class": c_name, **entry})

        ranked_findings.sort(key=lambda x: x["probability"], reverse=True)
        detected_findings.sort(key=lambda x: x["probability"], reverse=True)
        t_post = time.perf_counter()

        response_payload = {
            "model": os.path.basename(DEFAULT_MODEL_PATH),
            "provider": active_provider,
            "detected_findings": detected_findings,
            "predictions": results,
            "timing_ms": {
                "preprocess_ms": round((t_pre - t_start) * 1000.0, 2),
                "inference_ms": round((t_inf - t_pre) * 1000.0, 2),
                "postprocess_ms": round((t_post - t_inf) * 1000.0, 2),
                "total_server_ms": round((t_post - t_start) * 1000.0, 2),
            },
        }

        if include_gradcam:
            cam_disease = target_disease if (target_disease in CHEXPERT_14_CLASSES) else ranked_findings[0]["class"]
            cam_idx = CHEXPERT_14_CLASSES.index(cam_disease)
            response_payload["focus_disease_gradcam"] = cam_disease
            response_payload["gradcam_image"] = generate_gradcam_optional(pil_img, cam_idx)

        if generate_report:
            response_payload["clinical_report"] = generate_clinical_summary(detected_findings, ranked_findings)

        return response_payload

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"İşlem hatası: {str(exc)}")