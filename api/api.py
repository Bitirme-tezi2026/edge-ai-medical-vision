import base64
import io
import json
import logging
import os
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

# Not: src.dataset torch/torchvision import ettiği için sınıf listesi bağımlılıksız src.classes'tan alınır;
# böylece Grad-CAM istenmediği sürece torch belleğe yüklenmez (RPi 4 2GB).
from src.cam_utils import (  # noqa: E402
    attach_gradcam_hook,
    describe_cam_region,
    gradcam_map,
    infer_view,
    load_cam_model,
    matching_cam_checkpoint,
)
from src.classes import CHEXPERT_14_CLASSES  # noqa: E402
from src.clinical_prompt import (  # noqa: E402
    CLOSING_SENTENCE,
    FALLBACK_TOP_K,
    LLM_SYSTEM_MESSAGE,
    build_clinical_prompt,
)
from src.thermal import _run_vcgencmd, read_cpu_temp, vcgencmd_available  # noqa: E402
from src.thresholds import UNCALIBRATED_LABEL, load_threshold_config, thresholds_match_model  # noqa: E402

__all__ = ["CLOSING_SENTENCE", "FALLBACK_TOP_K", "LLM_SYSTEM_MESSAGE", "build_clinical_prompt", "app"]

logger = logging.getLogger("chexpert_api")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

DEFAULT_MODEL_PATH = os.getenv("ONNX_MODEL_PATH", str(BASE_DIR / "weights" / "structured_60.onnx"))
THRESHOLDS_PATH = os.getenv("THRESHOLDS_PATH", str(BASE_DIR / "results" / "thresholds.json"))
CHECKPOINT_PATH = os.getenv("PTH_CHECKPOINT_PATH", str(BASE_DIR / "checkpoints" / "best_densenet121.pth"))
# Grad-CAM modeli: "matched" (varsayılan) = sunulan ONNX ile eşleşen budanmış .pth, yoksa baseline;
# "baseline" = her zaman CHECKPOINT_PATH. GRADCAM_CHECKPOINT_PATH verilirse doğrudan o kullanılır.
GRADCAM_MODE = os.getenv("GRADCAM_MODE", "matched").lower()
GRADCAM_CHECKPOINT_PATH = os.getenv("GRADCAM_CHECKPOINT_PATH", "")
LLM_API_URL = os.getenv("LLM_API_URL", "http://localhost:11434/v1/chat/completions")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama3.1:8b")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "120"))
LLM_SEED = int(os.getenv("LLM_SEED", "42"))
# Düşünen modellerde (ör. qwen3.5) düşünme token'ları da bu sınıra dahildir; düşük değer boş rapora yol açar.
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "8000"))
ORT_INTRA_OP_THREADS = int(os.getenv("ORT_INTRA_OP_THREADS", "0"))  # 0 = ONNX Runtime varsayılanı
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "15"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_thresholds(json_path: str) -> dict[str, float]:
    """Geriye uyumluluk: yalnızca sınıf -> eşik sözlüğünü döndürür."""
    return load_threshold_config(json_path)["thresholds"]


def create_ort_session(onnx_path: str) -> ort.InferenceSession:
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX model dosyası bulunamadı: {onnx_path}")
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    available = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
    sess_options = ort.SessionOptions()
    if ORT_INTRA_OP_THREADS > 0:
        sess_options.intra_op_num_threads = ORT_INTRA_OP_THREADS
    return ort.InferenceSession(onnx_path, sess_options=sess_options, providers=providers)


def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    resized = pil_img.resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


def generate_clinical_summary(
    detected_findings: list[dict],
    top_findings: list[dict],
    gradcam_context: Optional[dict] = None,
) -> dict:
    prompt = build_clinical_prompt(detected_findings, top_findings, gradcam_context)

    payload = json.dumps({
        "model": LLM_MODEL_NAME,
        "messages": [
            {"role": "system", "content": LLM_SYSTEM_MESSAGE},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "seed": LLM_SEED,
        "max_tokens": LLM_MAX_TOKENS,
    }).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"

    req = urllib.request.Request(LLM_API_URL, data=payload, headers=headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=LLM_TIMEOUT_S) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        llm_ms = (time.perf_counter() - t0) * 1000.0
        choice = body["choices"][0]
        content = (choice["message"].get("content") or "").strip()
        # Boş veya token sınırında kesilmiş metin geçerli rapor değildir
        if choice.get("finish_reason") == "length":
            raise ValueError(f"LLM yanıtı token sınırında kesildi (LLM_MAX_TOKENS={LLM_MAX_TOKENS})")
        if not content:
            raise ValueError("LLM boş rapor döndürdü")
        return {"status": "ok", "model": LLM_MODEL_NAME, "latency_ms": round(llm_ms, 2), "summary": content}
    except Exception as exc:
        llm_ms = (time.perf_counter() - t0) * 1000.0
        logger.warning("LLM çağrısı başarısız: %s", exc)
        return {"status": "unavailable", "latency_ms": round(llm_ms, 2), "error": str(exc)}


# ----------------- LAZY GRAD-CAM (OPSİYONEL) ----------------- #

_gradcam_state = {"loaded": False, "model": None, "hook": None, "device": None, "checkpoint": None, "fallback_reason": None}


def planned_gradcam_checkpoint() -> str:
    """Grad-CAM için kullanılması planlanan checkpoint (yükleme denenmeden)."""
    if GRADCAM_CHECKPOINT_PATH:
        return GRADCAM_CHECKPOINT_PATH
    if GRADCAM_MODE == "baseline":
        return CHECKPOINT_PATH
    return matching_cam_checkpoint(DEFAULT_MODEL_PATH, CHECKPOINT_PATH)


def _ensure_gradcam_model() -> bool:
    if _gradcam_state["loaded"]:
        return True

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    planned = planned_gradcam_checkpoint()
    candidates = [planned] + ([CHECKPOINT_PATH] if planned != CHECKPOINT_PATH else [])
    for path in candidates:
        if not os.path.exists(path):
            _gradcam_state["fallback_reason"] = f"bulunamadı: {os.path.basename(path)}"
            continue
        try:
            pt_model = load_cam_model(path, device)
        except Exception as exc:  # ör. torch_pruning kurulu değil
            logger.warning("Grad-CAM modeli yüklenemedi (%s): %s", path, exc)
            _gradcam_state["fallback_reason"] = f"{os.path.basename(path)} yüklenemedi: {type(exc).__name__}"
            continue
        hook_data = attach_gradcam_hook(pt_model)
        _gradcam_state.update({"loaded": True, "model": pt_model, "hook": hook_data, "device": device, "checkpoint": path})
        if path != planned:
            logger.warning("Grad-CAM yedek checkpoint ile çalışıyor: %s (%s)", path, _gradcam_state["fallback_reason"])
        else:
            _gradcam_state["fallback_reason"] = None
        logger.info("Grad-CAM modeli yüklendi: %s (%s)", path, device)
        return True
    return False


def compute_gradcam(pil_img: Image.Image, target_class_idx: int, view: str = "frontal") -> Optional[tuple[np.ndarray, str]]:
    """Grad-CAM aktivasyon matrisini hesaplar ve anatomik zon metnini üretir (görsel kodlama yapmaz)."""
    if not _ensure_gradcam_model():
        return None

    from torchvision import transforms

    pt_model = _gradcam_state["model"]
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = tf(pil_img).unsqueeze(0).to(_gradcam_state["device"]).requires_grad_(True)
    cam_np = gradcam_map(pt_model, _gradcam_state["hook"], input_tensor, target_class_idx)
    del input_tensor

    w, h = pil_img.size
    cam_resized = cv2.resize(cam_np, (w, h))
    return cam_resized, describe_cam_region(cam_resized, view)


def encode_gradcam_overlay(pil_img: Image.Image, cam_resized: np.ndarray, alpha: float = 0.5) -> str:
    """Isı haritasını görüntüyle harmanlar, JPEG olarak kodlar ve Base64 data URI döndürür."""
    cv2_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heatmap_colored, alpha, cv2_img, 1 - alpha, 0)
    _, buffer = cv2.imencode(".jpg", overlay)
    return f"data:image/jpeg;base64,{base64.b64encode(buffer).decode('utf-8')}"


def generate_gradcam_with_region(
    pil_img: Image.Image, target_class_idx: int, alpha: float = 0.5, view: str = "frontal"
) -> Optional[tuple[str, str]]:
    cam_res = compute_gradcam(pil_img, target_class_idx, view=view)
    if cam_res is None:
        return None
    cam_resized, region_desc = cam_res
    return encode_gradcam_overlay(pil_img, cam_resized, alpha=alpha), region_desc


def generate_gradcam_optional(pil_img: Image.Image, target_class_idx: int, alpha: float = 0.5) -> Optional[str]:
    res = generate_gradcam_with_region(pil_img, target_class_idx, alpha=alpha)
    return res[0] if res else None


# ----------------- FASTAPI UYGULAMASI ----------------- #

ort_session = create_ort_session(DEFAULT_MODEL_PATH)
ort_input_name = ort_session.get_inputs()[0].name
active_provider = ort_session.get_providers()[0]
THRESHOLD_CONFIG = load_threshold_config(THRESHOLDS_PATH)
OPTIMAL_THRESHOLDS = THRESHOLD_CONFIG["thresholds"]
UNCALIBRATED_CLASSES = set(THRESHOLD_CONFIG["uncalibrated_classes"])
THRESHOLDS_MATCH = thresholds_match_model(THRESHOLD_CONFIG, DEFAULT_MODEL_PATH)

if not THRESHOLD_CONFIG["loaded"]:
    logger.warning("Eşik dosyası bulunamadı (%s); tüm sınıflar 0.50 eşiğiyle çalışıyor.", THRESHOLDS_PATH)
elif THRESHOLDS_MATCH is False:
    logger.warning(
        "Eşik dosyası '%s' modeli için kalibre edilmiş, ancak sunulan model '%s'. detected_findings ve LLM "
        "raporları bu model için kalibre edilmemiş eşiklerle üretilecek.",
        THRESHOLD_CONFIG["model"], os.path.basename(DEFAULT_MODEL_PATH),
    )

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
        "ort_version": ort.__version__,
        "intra_op_threads": ORT_INTRA_OP_THREADS if ORT_INTRA_OP_THREADS > 0 else "auto",
        "thresholds_loaded": THRESHOLD_CONFIG["loaded"],
        "thresholds_path": THRESHOLDS_PATH,
        "thresholds_model": THRESHOLD_CONFIG["model"],
        "thresholds_match": THRESHOLDS_MATCH,
        "uncalibrated_classes": sorted(UNCALIBRATED_CLASSES, key=CHEXPERT_14_CLASSES.index),
        "gradcam_mode": GRADCAM_MODE,
        "gradcam_checkpoint": os.path.basename(planned_gradcam_checkpoint()),
        "gradcam_loaded_checkpoint": (
            os.path.basename(_gradcam_state["checkpoint"]) if _gradcam_state["checkpoint"] else None
        ),
        "gradcam_fallback_reason": _gradcam_state["fallback_reason"],
        "max_upload_mb": MAX_UPLOAD_MB,
    }


@app.get("/thermal")
def thermal_status():
    """Sunucu CPU sıcaklığı ve throttle durumu (vcgencmd yalnızca Raspberry Pi'de; diğer sistemlerde available=false)."""
    if not vcgencmd_available():
        return {"available": False, "temp_c": None, "throttled": None}
    return {"available": True, "temp_c": read_cpu_temp(), "throttled": _run_vcgencmd("get_throttled")}


def _ms(t_from: float, t_to: float) -> float:
    return round((t_to - t_from) * 1000.0, 2)


@app.post("/predict")
async def predict_xray(
    file: UploadFile = File(...),
    target_disease: Optional[str] = Query(default=None),
    include_gradcam: bool = Query(default=False, description="Grad-CAM ısı haritası üret (ek gecikme ekler)"),
    gradcam_format: Literal["image", "text"] = Query(
        default="image",
        description=(
            "Grad-CAM çıktı biçimi: 'image' = anatomik zon metni + Base64 JPEG ısı haritası, "
            "'text' = yalnızca anatomik zon metni (Spatial-Text Bridge; görsel kodlama atlanır)"
        ),
    ),
    view: Optional[Literal["frontal", "lateral"]] = Query(
        default=None,
        description="Görüntü yönü. Verilmezse dosya adından çıkarılır (…lateral… -> lateral, aksi halde frontal).",
    ),
    generate_report: bool = Query(default=False, description="Yerel LLM ile klinik özet üret"),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Lütfen geçerli bir görsel yükleyin.")

    t_start = time.perf_counter()
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Görsel boyutu {MAX_UPLOAD_MB:.0f} MB sınırını aşıyor.")
    try:
        # Yalnızca JPEG/PNG çözücüleri denenir: içerik türü istemcinin beyanıdır, güvenilmez
        pil_img = Image.open(io.BytesIO(contents), formats=("JPEG", "PNG")).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="Görsel çözümlenemedi; geçerli bir JPEG veya PNG dosyası yükleyin.")
    resolved_view = infer_view(file.filename, view)

    try:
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
                "calibrated": c_name not in UNCALIBRATED_CLASSES,
            }
            if c_name in UNCALIBRATED_CLASSES:
                entry["calibration_note"] = UNCALIBRATED_LABEL
            results[c_name] = entry
            if c_name != "No Finding":
                ranked_findings.append({"class": c_name, **entry})
                if is_detected:
                    detected_findings.append({"class": c_name, **entry})

        ranked_findings.sort(key=lambda x: x["probability"], reverse=True)
        detected_findings.sort(key=lambda x: x["probability"], reverse=True)
        t_post = time.perf_counter()

        timing = {
            "preprocess_ms": _ms(t_start, t_pre),
            "inference_ms": _ms(t_pre, t_inf),
            "postprocess_ms": _ms(t_inf, t_post),
            "gradcam_ms": 0.0,
            "encode_ms": 0.0,
            "llm_ms": 0.0,
            "total_server_ms": 0.0,
        }

        response_payload = {
            "model": os.path.basename(DEFAULT_MODEL_PATH),
            "provider": active_provider,
            "view": resolved_view,
            "thresholds_match": THRESHOLDS_MATCH,
            "detected_findings": detected_findings,
            "predictions": results,
            "timing_ms": timing,
        }

        gradcam_context = None
        if include_gradcam:
            # Öncelik: istenen sınıf > eşiği aşan en olası bulgu > (bulgu yoksa) en yüksek ham olasılık.
            # Eşikler sınıfa özgü olduğundan en yüksek ham olasılıklı sınıf eşiğini aşmamış olabilir.
            if target_disease in CHEXPERT_14_CLASSES:
                cam_disease = target_disease
            else:
                cam_disease = (detected_findings or ranked_findings)[0]["class"]
            cam_idx = CHEXPERT_14_CLASSES.index(cam_disease)

            t_cam0 = time.perf_counter()
            cam_res = compute_gradcam(pil_img, cam_idx, view=resolved_view)
            t_cam1 = time.perf_counter()
            timing["gradcam_ms"] = _ms(t_cam0, t_cam1)

            cam_img, cam_region = None, None
            if cam_res is not None:
                cam_resized, cam_region = cam_res
                if gradcam_format == "image":
                    t_enc0 = time.perf_counter()
                    cam_img = encode_gradcam_overlay(pil_img, cam_resized)
                    timing["encode_ms"] = _ms(t_enc0, time.perf_counter())

            response_payload["focus_disease_gradcam"] = cam_disease
            response_payload["gradcam_format"] = gradcam_format
            response_payload["gradcam_checkpoint"] = (
                os.path.basename(_gradcam_state["checkpoint"]) if _gradcam_state["checkpoint"] else None
            )
            response_payload["gradcam_region"] = cam_region
            response_payload["gradcam_image"] = cam_img
            gradcam_context = {"disease": cam_disease, "region": cam_region}

        if generate_report:
            t_llm0 = time.perf_counter()
            response_payload["clinical_report"] = generate_clinical_summary(
                detected_findings, ranked_findings, gradcam_context=gradcam_context
            )
            timing["llm_ms"] = _ms(t_llm0, time.perf_counter())

        timing["total_server_ms"] = _ms(t_start, time.perf_counter())
        return response_payload

    except Exception:
        error_id = uuid.uuid4().hex[:8]
        logger.exception("/predict işlenirken hata (hata kimliği: %s)", error_id)
        raise HTTPException(status_code=500, detail=f"Sunucu iç hatası (hata kimliği: {error_id}).")
