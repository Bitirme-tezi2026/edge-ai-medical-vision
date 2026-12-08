import argparse
import csv
import os
import time
import numpy as np
import pandas as pd
import requests

from src.thermal import report_throttled, wait_for_cooldown


def resolve_data_root(user_root: str) -> str:
    if user_root and os.path.exists(user_root):
        return user_root
    if os.path.exists(r"E:\Kaggle-VeriSeti-Tez"):
        return r"E:\Kaggle-VeriSeti-Tez"
    return "data"


def run_e2e_benchmark(
    api_url: str,
    data_root: str,
    tag: str,
    warmup_runs: int = 10,
    max_images: int = 0,
    include_gradcam: bool = False,
    generate_report: bool = False,
    gradcam_format: str = "image",
):
    resolved_root = resolve_data_root(data_root)
    valid_csv = os.path.join(resolved_root, "valid.csv")
    if not os.path.exists(valid_csv):
        raise FileNotFoundError(f"valid.csv bulunamadı: {valid_csv}")

    base_url = api_url.rstrip("/")
    health_resp = requests.get(f"{base_url}/health", timeout=10)
    health_resp.raise_for_status()
    health_info = health_resp.json()

    print(f"API Adresi      : {base_url}")
    print(f"Sunucu Modeli   : {health_info.get('model')} ({health_info.get('provider')})")
    print(f"Senaryo Etiketi : {tag}")
    print(f"Grad-CAM / LLM  : gradcam={include_gradcam} ({gradcam_format}), report={generate_report}")

    df = pd.read_csv(valid_csv)
    image_paths = []
    for rel_path in df["Path"]:
        clean_rel = rel_path.replace("CheXpert-v1.0-small/", "")
        full_path = os.path.join(resolved_root, clean_rel)
        if os.path.exists(full_path):
            image_paths.append(full_path)

    if max_images > 0:
        image_paths = image_paths[:max_images]

    if not image_paths:
        raise RuntimeError("Test edilecek doğrulama görseli bulunamadı.")

    predict_endpoint = f"{base_url}/predict"
    params = {
        "include_gradcam": str(include_gradcam).lower(),
        "generate_report": str(generate_report).lower(),
    }
    if include_gradcam:
        # Eski sunucularla uyumluluk için yalnızca Grad-CAM açıkken gönderilir
        params["gradcam_format"] = gradcam_format

    wait_for_cooldown(str(health_info.get("model")))

    print(f"\n{warmup_runs} adet ısınma (warm-up) isteği gönderiliyor...")
    for i in range(min(warmup_runs, len(image_paths))):
        with open(image_paths[i], "rb") as f:
            requests.post(predict_endpoint, files={"file": ("xray.jpg", f, "image/jpeg")}, params=params, timeout=60)

    print(f"{len(image_paths)} görüntü için uçtan uca (E2E) test başlatılıyor...")
    records = []
    for idx, img_path in enumerate(image_paths):
        with open(img_path, "rb") as f:
            img_bytes = f.read()

        t0 = time.perf_counter()
        resp = requests.post(
            predict_endpoint,
            files={"file": (os.path.basename(img_path), img_bytes, "image/jpeg")},
            params=params,
            timeout=60,
        )
        t1 = time.perf_counter()
        resp.raise_for_status()

        data = resp.json()
        timing = data.get("timing_ms", {})
        client_e2e_ms = (t1 - t0) * 1000.0
        server_total_ms = float(timing.get("total_server_ms", 0.0))
        network_ms = max(0.0, client_e2e_ms - server_total_ms)

        llm_info = data.get("clinical_report", {})
        llm_ms = float(llm_info.get("latency_ms", 0.0)) if isinstance(llm_info, dict) else 0.0

        records.append({
            "image_idx": idx,
            "client_e2e_ms": round(client_e2e_ms, 2),
            "network_overhead_ms": round(network_ms, 2),
            "server_total_ms": round(server_total_ms, 2),
            "preprocess_ms": round(float(timing.get("preprocess_ms", 0.0)), 2),
            "inference_ms": round(float(timing.get("inference_ms", 0.0)), 2),
            "postprocess_ms": round(float(timing.get("postprocess_ms", 0.0)), 2),
            "llm_latency_ms": round(llm_ms, 2),
            "gradcam_ms": round(float(timing.get("gradcam_ms", 0.0)), 2),
            "encode_ms": round(float(timing.get("encode_ms", 0.0)), 2),
            "llm_ms": round(float(timing.get("llm_ms", 0.0)), 2),
        })

    os.makedirs("results", exist_ok=True)
    detail_csv = os.path.join("results", f"e2e_details_{tag}.csv")
    with open(detail_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    def stats(col: str):
        arr = np.array([r[col] for r in records])
        return round(float(np.mean(arr)), 2), round(float(np.percentile(arr, 50)), 2), round(float(np.percentile(arr, 95)), 2)

    e2e_mean, e2e_p50, e2e_p95 = stats("client_e2e_ms")
    net_mean, net_p50, _ = stats("network_overhead_ms")
    srv_mean, srv_p50, _ = stats("server_total_ms")
    inf_mean, inf_p50, _ = stats("inference_ms")
    llm_mean, _, _ = stats("llm_latency_ms")
    cam_mean, _, _ = stats("gradcam_ms")
    enc_mean, _, _ = stats("encode_ms")

    summary_row = {
        "tag": tag,
        "model": health_info.get("model"),
        "provider": health_info.get("provider"),
        "num_requests": len(records),
        "include_gradcam": include_gradcam,
        "generate_report": generate_report,
        "client_e2e_mean_ms": e2e_mean,
        "client_e2e_p50_ms": e2e_p50,
        "client_e2e_p95_ms": e2e_p95,
        "network_mean_ms": net_mean,
        "network_p50_ms": net_p50,
        "server_total_mean_ms": srv_mean,
        "server_total_p50_ms": srv_p50,
        "inference_mean_ms": inf_mean,
        "inference_p50_ms": inf_p50,
        "llm_mean_ms": llm_mean,
        "effective_throughput_rps": round(1000.0 / e2e_mean, 2) if e2e_mean > 0 else 0.0,
        "gradcam_format": gradcam_format if include_gradcam else "",
        "gradcam_mean_ms": cam_mean,
        "encode_mean_ms": enc_mean,
    }

    summary_csv = os.path.join("results", f"e2e_summary_{tag}.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_row.keys()))
        writer.writeheader()
        writer.writerow(summary_row)

    print("\n" + "=" * 72)
    print(f"E2E ÖZET SONUÇLARI ({tag})")
    print("=" * 72)
    for k, v in summary_row.items():
        print(f"{k:<26}: {v}")
    print("=" * 72)
    print(f"Detaylı kayıtlar : {detail_csv}")
    print(f"Özet tablo       : {summary_csv}")
    report_throttled()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 3 End-to-End API Latency Benchmark")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="FastAPI server base URL")
    parser.add_argument("--data-root", default="", help="CheXpert dataset directory")
    parser.add_argument("--tag", default="local_rtx3080", help="Scenario label for output CSVs")
    parser.add_argument("--warmup", type=int, default=10, help="Number of warm-up requests")
    parser.add_argument("--max-images", type=int, default=0, help="Limit number of images (0 = all 234)")
    parser.add_argument("--gradcam", action="store_true", help="Enable Grad-CAM generation")
    parser.add_argument("--report", action="store_true", help="Enable local LLM clinical summary")
    parser.add_argument("--gradcam-format", choices=["image", "text"], default="image",
                        help="Grad-CAM output: image (zone text + Base64 heatmap) or text (zone text only)")
    args = parser.parse_args()

    run_e2e_benchmark(
        api_url=args.url,
        data_root=args.data_root,
        tag=args.tag,
        warmup_runs=args.warmup,
        max_images=args.max_images,
        include_gradcam=args.gradcam,
        generate_report=args.report,
        gradcam_format=args.gradcam_format,
    )