import base64
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Literal, Optional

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
from src.thermal import _run_vcgencmd, read_cpu_temp, vcgencmd_available

DEFAULT_MODEL_PATH = os.getenv("ONNX_MODEL_PATH", str(BASE_DIR / "weights" / "structured_60.onnx"))
THRESHOLDS_PATH = os.getenv("THRESHOLDS_PATH", str(BASE_DIR / "results" / "thresholds.json"))
CHECKPOINT_PATH = os.getenv("PTH_CHECKPOINT_PATH", str(BASE_DIR / "checkpoints" / "best_densenet121.pth"))
LLM_API_URL = os.getenv("LLM_API_URL", "http://localhost:11434/v1/chat/completions")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama3.1:8b")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "120"))

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Eşik üstü bulgu yoksa LLM'e verilecek en yüksek olasılıklı eşik altı bulgu sayısı
FALLBACK_TOP_K = 3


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


CLOSING_SENTENCE = "Bu değerlendirme, yapay zeka destekli bir ön değerlendirme olup uzman hekim tarafından doğrulanmalıdır."
LLM_SYSTEM_MESSAGE = (
    "Resmi Türkçe radyoloji dilinde, yalnızca verilen verilere dayanan tek paragraflık "
    "klinik değerlendirme yazan karar destek asistanısın."
)


def build_clinical_prompt(
    detected_findings: list[dict],
    top_findings: list[dict],
    gradcam_context: Optional[dict] = None,
) -> str:
    """LLM'e gönderilecek 'Klinik Değerlendirme' istemini oluşturur (yan etkisiz, çevrimdışı test edilebilir)."""
    has_region = bool(gradcam_context) and gradcam_context.get("region") is not None

    # Durum A: en az bir bulgu eşiği aşıyor -> tüm eşik üstü bulgular verilir.
    # Durum B: hiçbir bulgu eşiği aşmıyor -> en yüksek olasılıklı FALLBACK_TOP_K eşik altı bulgu verilir.
    if detected_findings:
        provided = detected_findings
        n = len(provided)
        status_label = "eşik üstü"
        list_header = f"Sana Optimal-F1 eşik değerini aşan {n} bulgu verilmiştir."
        task = (
            ("Görev: Bu bulguların birbiriyle klinik ilişkisini sentezle" if n > 1
             else "Görev: Bu bulguyu klinik açıdan değerlendir")
            + (" ve Grad-CAM odak bölgesiyle anatomik uyumunu değerlendir." if has_region else ".")
        )
    else:
        provided = top_findings[:FALLBACK_TOP_K]
        n = len(provided)
        status_label = "eşik altı"
        list_header = (
            f"Hiçbir patoloji Optimal-F1 eşik değerini aşmamıştır; en yakın {n} olasılık aşağıdadır."
        )
        task = (
            "Görev: Eşik değerini aşan bir patoloji saptanmadığını açıkça belirt; eşik altı olasılıklara "
            "yalnızca kısaca değin ve bunları bulgu olarak sunma."
            + (" Grad-CAM odak bölgesinden hastalık tanısı çıkarma." if has_region else "")
        )

    findings_text = "\n".join(
        f"{i}. {item['class']} (olasılık: %{item['percentage']}, eşik: {item['threshold']}, {status_label})"
        for i, item in enumerate(provided, start=1)
    )

    lines = [
        "Aşağıdaki akciğer röntgeni yapay zeka çıktılarına dayanarak hekim için tek paragraflık bir "
        "klinik değerlendirme yaz.",
        "",
        list_header,
        findings_text,
    ]
    if has_region:
        lines += ["", f"Odak Bölgesi (Grad-CAM, {gradcam_context['disease']}): {gradcam_context['region']}"]
    lines += ["", task, ""]

    rules = [
        "Çıktı, resmi Türkçe radyoloji dilinde 3 ila 4 cümlelik tek bir düz metin paragrafı olmalıdır; "
        "başlık, Markdown, madde işareti, selamlama veya giriş/kapanış dolgu cümlesi kullanma.",
        "Destek Cihazları (Support Devices) bir hastalık değildir; tüp, kateter veya hat gibi tıbbi cihaz "
        "varlığını ifade eder ve patoloji olarak yorumlanmamalıdır.",
        "Bulgu Yok (No Finding) patoloji yokluğunu ifade eder.",
        "Verilen listede olmayan hiçbir bulgu, semptom, tedavi önerisi, sayı veya sayısal değer uydurma.",
    ]
    if detected_findings:
        rules.append(f"{n} dışında hiçbir bulgu sayısı veya sıralama belirtme.")
    if not has_region:
        rules.append("Odak bölgesi bilgisi verilmemiştir; anatomik konum tahmin etme.")
    rules += [
        "Kesin tanı koyma.",
        f"Paragrafın son cümlesi tam olarak şu olmalıdır: \"{CLOSING_SENTENCE}\"",
    ]
    lines.append("KURALLAR:")
    lines += [f"{i}. {rule}" for i, rule in enumerate(rules, start=1)]
    return "\n".join(lines)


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
        "max_tokens": 2500,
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
        content = body["choices"][0]["message"]["content"].strip()
        return {"status": "ok", "model": LLM_MODEL_NAME, "latency_ms": round(llm_ms, 2), "summary": content}
    except Exception as exc:
        llm_ms = (time.perf_counter() - t0) * 1000.0
        return {"status": "unavailable", "latency_ms": round(llm_ms, 2), "error": str(exc)}


# ----------------- LAZY GRAD-CAM (OPSİYONEL) ----------------- #

_gradcam_state = {"loaded": False, "model": None, "hook": None, "device": None}


def compute_gradcam(pil_img: Image.Image, target_class_idx: int) -> Optional[tuple[np.ndarray, str]]:
    """Grad-CAM aktivasyon matrisini hesaplar ve anatomik zon metnini üretir (görsel kodlama yapmaz)."""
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

        def _fh(m, i, o):
            hook_data["activations"] = o
            o.register_hook(lambda g: hook_data.update({"gradients": g}))

        target_layer.register_forward_hook(_fh)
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
    cam_np = cam.detach().cpu().numpy()

    # Bellek (RPi 4 2GB): aktivasyon/gradyan tensörleri ve hesaplama grafiği bir sonraki isteğe kadar tutulmasın
    hook_data["activations"] = None
    hook_data["gradients"] = None
    del output, input_tensor, gradients, activations, weights, cam
    pt_model.zero_grad(set_to_none=True)

    w, h = pil_img.size
    cam_resized = cv2.resize(cam_np, (w, h))

    high_act = cam_resized >= 0.60
    if np.any(high_act):
        ys, xs = np.where(high_act)
        cx, cy = float(np.mean(xs)) / w, float(np.mean(ys)) / h
        horiz = (
            "sağ hemitoraks (radyolojik sağ)"
            if cx < 0.38
            else ("sol hemitoraks (radyolojik sol)" if cx > 0.62 else "merkezi mediastinal/kardiyak bölge")
        )
        vert = "üst zon (apikal)" if cy < 0.35 else ("alt zon (bazal)" if cy > 0.65 else "orta zon (hiler)")
        coverage = round(float(np.mean(high_act)) * 100.0, 1)
        region_desc = f"{horiz}, {vert} (yüksek aktivasyon alanı: %{coverage})"
    else:
        region_desc = "belirgin lokalize yüksek aktivasyon odağı saptanmadı (yaygın düşük aktivasyon)"

    return cam_resized, region_desc


def encode_gradcam_overlay(pil_img: Image.Image, cam_resized: np.ndarray, alpha: float = 0.5) -> str:
    """Isı haritasını görüntüyle harmanlar, JPEG olarak kodlar ve Base64 data URI döndürür."""
    cv2_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heatmap_colored, alpha, cv2_img, 1 - alpha, 0)
    _, buffer = cv2.imencode(".jpg", overlay)
    return f"data:image/jpeg;base64,{base64.b64encode(buffer).decode('utf-8')}"


def generate_gradcam_with_region(pil_img: Image.Image, target_class_idx: int, alpha: float = 0.5) -> Optional[tuple[str, str]]:
    cam_res = compute_gradcam(pil_img, target_class_idx)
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
        "thresholds_loaded": os.path.exists(THRESHOLDS_PATH),
        "thresholds_path": THRESHOLDS_PATH,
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
    generate_report: bool = Query(default=False, description="Yerel LLM ile klinik özet üret"),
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
            "detected_findings": detected_findings,
            "predictions": results,
            "timing_ms": timing,
        }

        gradcam_context = None
        if include_gradcam:
            cam_disease = target_disease if (target_disease in CHEXPERT_14_CLASSES) else ranked_findings[0]["class"]
            cam_idx = CHEXPERT_14_CLASSES.index(cam_disease)

            t_cam0 = time.perf_counter()
            cam_res = compute_gradcam(pil_img, cam_idx)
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

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"İşlem hatası: {str(exc)}")
