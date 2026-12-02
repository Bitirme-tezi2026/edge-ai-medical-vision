import argparse
import csv
import json
import os
import time
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image

from src.thermal import report_throttled, wait_for_cooldown


def resolve_data_root(user_root: str) -> str:
    if user_root and os.path.exists(user_root):
        return user_root
    if os.path.exists(r"E:\Kaggle-VeriSeti-Tez"):
        return r"E:\Kaggle-VeriSeti-Tez"
    return "data"


def resolve_model_path(user_model: str) -> str:
    if user_model and os.path.exists(user_model):
        return user_model
    for candidate in [
        os.path.join("weights", "structured_60.onnx"),
        os.path.join("models", "structured_60.onnx"),
        os.path.join("onnx_models", "structured_60.onnx"),
        "structured_60.onnx",
    ]:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError("ONNX model dosyası bulunamadı. --model ile tam yol belirtin.")


def preprocess_image(img_path: str) -> np.ndarray:
    with Image.open(img_path) as img:
        img = img.convert("RGB").resize((224, 224), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


def run_phase2_benchmark(model_path: str, data_root: str, tag: str, warmup_runs: int = 10):
    resolved_model = resolve_model_path(model_path)
    resolved_root = resolve_data_root(data_root)
    valid_csv = os.path.join(resolved_root, "valid.csv")
    if not os.path.exists(valid_csv):
        raise FileNotFoundError(f"valid.csv bulunamadı: {valid_csv}")

    thresholds_path = os.path.join("results", "thresholds.json")
    if os.path.exists(thresholds_path):
        with open(thresholds_path, "r", encoding="utf-8") as f:
            th_data = json.load(f)
        th_dict = th_data.get("thresholds", th_data)
        thresholds = np.array([float(v) for v in th_dict.values()], dtype=np.float32)
    else:
        thresholds = np.full((14,), 0.5, dtype=np.float32)

    available = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
    session = ort.InferenceSession(resolved_model, providers=providers)
    active_provider = session.get_providers()[0]
    input_name = session.get_inputs()[0].name

    df = pd.read_csv(valid_csv)
    image_paths = []
    for rel_path in df["Path"]:
        clean_rel = rel_path.replace("CheXpert-v1.0-small/", "")
        full_path = os.path.join(resolved_root, clean_rel)
        if os.path.exists(full_path):
            image_paths.append(full_path)

    print(f"Model           : {os.path.basename(resolved_model)} ({active_provider})")
    print(f"Senaryo Etiketi : {tag}")
    print(f"Görüntü Sayısı  : {len(image_paths)} (Warm-up: {warmup_runs})")

    wait_for_cooldown(os.path.basename(resolved_model))

    for i in range(min(warmup_runs, len(image_paths))):
        x = preprocess_image(image_paths[i])
        logits = session.run(None, {input_name: x})[0]
        probs = 1.0 / (1.0 + np.exp(-logits))
        _ = probs >= thresholds

    records = []
    for idx, img_path in enumerate(image_paths):
        t0 = time.perf_counter()
        x = preprocess_image(img_path)
        t1 = time.perf_counter()
        logits = session.run(None, {input_name: x})[0]
        t2 = time.perf_counter()
        probs = 1.0 / (1.0 + np.exp(-logits))
        _ = probs >= thresholds
        t3 = time.perf_counter()

        records.append({
            "image_idx": idx,
            "single_e2e_ms": round((t3 - t0) * 1000.0, 2),
            "io_preprocess_ms": round((t1 - t0) * 1000.0, 2),
            "inference_ms": round((t2 - t1) * 1000.0, 2),
            "postprocess_ms": round((t3 - t2) * 1000.0, 2),
        })

    os.makedirs("results", exist_ok=True)
    detail_csv = os.path.join("results", f"phase2_details_{tag}.csv")
    with open(detail_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    def stats(col: str):
        arr = np.array([r[col] for r in records])
        return round(float(np.mean(arr)), 2), round(float(np.percentile(arr, 50)), 2), round(float(np.percentile(arr, 95)), 2)

    e2e_mean, e2e_p50, e2e_p95 = stats("single_e2e_ms")
    pre_mean, _, _ = stats("io_preprocess_ms")
    inf_mean, inf_p50, _ = stats("inference_ms")
    post_mean, _, _ = stats("postprocess_ms")

    summary_row = {
        "tag": tag,
        "model": os.path.basename(resolved_model),
        "provider": active_provider,
        "num_images": len(records),
        "single_e2e_mean_ms": e2e_mean,
        "single_e2e_p50_ms": e2e_p50,
        "single_e2e_p95_ms": e2e_p95,
        "io_preprocess_mean_ms": pre_mean,
        "inference_mean_ms": inf_mean,
        "inference_p50_ms": inf_p50,
        "postprocess_mean_ms": post_mean,
        "throughput_fps": round(1000.0 / e2e_mean, 2) if e2e_mean > 0 else 0.0,
    }

    summary_csv = os.path.join("results", f"phase2_summary_{tag}.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_row.keys()))
        writer.writeheader()
        writer.writerow(summary_row)

    print("\n" + "=" * 68)
    print(f"FAZ 2 SAF TEK CİHAZ E2E SONUÇLARI ({tag})")
    print("=" * 68)
    for k, v in summary_row.items():
        print(f"{k:<24}: {v}")
    print("=" * 68)
    report_throttled()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 Pure Single-Device E2E Benchmark (No HTTP)")
    parser.add_argument("--model", default="", help="Path to structured_60.onnx")
    parser.add_argument("--data-root", default="", help="CheXpert dataset directory")
    parser.add_argument("--tag", default="rtx3080", help="Hardware label for output CSVs")
    parser.add_argument("--warmup", type=int, default=10, help="Number of warm-up runs")
    args = parser.parse_args()

    run_phase2_benchmark(
        model_path=args.model,
        data_root=args.data_root,
        tag=args.tag,
        warmup_runs=args.warmup,
    )