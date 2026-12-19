import argparse
import csv
import json
import os
import re
import time
from typing import Optional

import numpy as np
import pandas as pd
import requests

from src.paths import resolve_data_root
from src.thermal import (
    COOLDOWN_INTERVAL_S,
    COOLDOWN_THRESHOLD_C,
    COOLDOWN_TIMEOUT_S,
    THROTTLE_BITS,
    report_throttled,
    wait_for_cooldown,
)


# ----------------- UZAK (SUNUCU TARAFI) ISIL KONTROL ----------------- #

def fetch_remote_thermal(base_url: str) -> Optional[dict]:
    """Sunucunun /thermal ucunu okur; uç yoksa (eski sunucu) veya erişilemezse None döner."""
    try:
        resp = requests.get(f"{base_url}/thermal", timeout=10)
        if resp.status_code != 200:
            return None
        return resp.json()
    except (requests.RequestException, ValueError):
        return None


def remote_wait_for_cooldown(base_url: str, label: str) -> bool:
    """Sunucu CPU'su eşiğin altına inene kadar bekler. Uzak ölçüm yapılamazsa False döner."""
    info = fetch_remote_thermal(base_url)
    if not info or not info.get("available") or info.get("temp_c") is None:
        return False

    start_temp = temp = float(info["temp_c"])
    waited = 0.0
    while temp >= COOLDOWN_THRESHOLD_C and waited < COOLDOWN_TIMEOUT_S:
        time.sleep(COOLDOWN_INTERVAL_S)
        waited += COOLDOWN_INTERVAL_S
        info = fetch_remote_thermal(base_url)
        if not info or info.get("temp_c") is None:
            break
        temp = float(info["temp_c"])

    print(f"[Soğuma/uzak] {label} | başlangıç {start_temp:.1f}°C -> bitiş {temp:.1f}°C ({waited:.0f} sn)")
    if temp >= COOLDOWN_THRESHOLD_C:
        print(f"[Soğuma/uzak] UYARI: {COOLDOWN_TIMEOUT_S:.0f} sn içinde {COOLDOWN_THRESHOLD_C:.0f}°C altına "
              "inilemedi, teste devam ediliyor.")
    return True


def remote_report_throttled(base_url: str) -> bool:
    """Sunucunun vcgencmd get_throttled çıktısını raporlar. Uzak ölçüm yapılamazsa False döner."""
    info = fetch_remote_thermal(base_url)
    text = info.get("throttled") if info and info.get("available") else None
    if not text:
        return False

    match = re.search(r"throttled=(0x[0-9a-fA-F]+)", text)
    if not match:
        print(f"[Throttling/uzak] Ayrıştırılamayan çıktı: {text}")
        return True
    value = int(match.group(1), 16)
    if value == 0:
        print(f"[Throttling/uzak] {text} -> throttling yok (0x0)")
        return True
    print(f"[Throttling/uzak] {text} -> UYARI: 0x0 değil, ölçümler kısıtlamadan etkilenmiş olabilir!")
    for bit, meaning in THROTTLE_BITS.items():
        if value & (1 << bit):
            print(f"    bit {bit}: {meaning}")
    return True


# ----------------- BENCHMARK ----------------- #

def _llm_status(data: dict, generate_report: bool) -> str:
    if not generate_report:
        return ""
    report = data.get("clinical_report")
    if not isinstance(report, dict):
        return "missing"
    status = str(report.get("status", "missing"))
    # Eski sunucular boş metne de "ok" diyordu; boş rapor başarı sayılmaz
    return "empty" if status == "ok" and _llm_chars(data) == 0 else status


def _llm_chars(data: dict) -> int:
    """LLM rapor metninin karakter sayısı (rapor yoksa 0)."""
    report = data.get("clinical_report")
    return len((report.get("summary") or "").strip()) if isinstance(report, dict) else 0


def ensure_new_outputs(paths: list[str]) -> None:
    """Kaydedilmiş tez sonuçlarının üzerine yazılmasını önler."""
    existing = [p for p in paths if p and os.path.exists(p)]
    if existing:
        raise FileExistsError(f"Sonuç dosyası zaten var, üzerine yazılmaz: {', '.join(existing)}. Yeni bir --tag / dosya adı verin.")


def run_e2e_benchmark(
    api_url: str,
    data_root: str,
    tag: str,
    warmup_runs: int = 10,
    max_images: int = 0,
    include_gradcam: bool = False,
    generate_report: bool = False,
    gradcam_format: str = "image",
    timeout_s: float = 60.0,
    remote_thermal: bool = False,
    save_responses: str = "",
):
    detail_csv = os.path.join("results", f"e2e_details_{tag}.csv")
    summary_csv = os.path.join("results", f"e2e_summary_{tag}.csv")
    ensure_new_outputs([detail_csv, summary_csv, save_responses])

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
    print(f"İstek zaman aşımı: {timeout_s:.0f} sn")
    if health_info.get("thresholds_loaded") is False:
        print(f"UYARI: Sunucu eşik dosyasını bulamadı ({health_info.get('thresholds_path')}); tüm sınıflar 0.5 eşiğiyle çalışıyor!")

    df = pd.read_csv(valid_csv)
    has_view_col = "Frontal/Lateral" in df.columns
    image_items = []
    missing = 0
    for _, row in df.iterrows():
        clean_rel = str(row["Path"]).replace("CheXpert-v1.0-small/", "")
        full_path = os.path.join(resolved_root, clean_rel)
        view = str(row["Frontal/Lateral"]).strip().lower() if has_view_col else ""
        if view not in ("frontal", "lateral"):
            view = "lateral" if "lateral" in os.path.basename(clean_rel).lower() else "frontal"
        if os.path.exists(full_path):
            image_items.append((clean_rel, full_path, view))
        else:
            missing += 1

    if missing:
        print(f"UYARI: valid.csv içindeki {missing} görüntü diskte bulunamadı ve atlandı "
              f"(veri kökü: {resolved_root}); cihazlar arası görüntü kümesi farklı olabilir!")

    if max_images > 0:
        image_items = image_items[:max_images]

    if not image_items:
        raise RuntimeError("Test edilecek doğrulama görseli bulunamadı.")

    predict_endpoint = f"{base_url}/predict"
    params = {
        "include_gradcam": str(include_gradcam).lower(),
        "generate_report": str(generate_report).lower(),
    }
    if include_gradcam:
        # Eski sunucularla uyumluluk için yalnızca Grad-CAM açıkken gönderilir
        params["gradcam_format"] = gradcam_format

    use_remote_thermal = False
    if remote_thermal:
        use_remote_thermal = remote_wait_for_cooldown(base_url, str(health_info.get("model")))
        if not use_remote_thermal:
            print("[Soğuma/uzak] Sunucuda /thermal yok veya vcgencmd kullanılamıyor; yerel kontrole dönülüyor.")
    if not use_remote_thermal:
        wait_for_cooldown(str(health_info.get("model")))

    print(f"\n{warmup_runs} adet ısınma (warm-up) isteği gönderiliyor...")
    warmup_failures = 0
    for i in range(min(warmup_runs, len(image_items))):
        try:
            with open(image_items[i][1], "rb") as f:
                w_resp = requests.post(predict_endpoint, files={"file": ("xray.jpg", f, "image/jpeg")},
                                       params={**params, "view": image_items[i][2]}, timeout=timeout_s)
            w_resp.raise_for_status()
            w_status = _llm_status(w_resp.json(), generate_report)
            if generate_report and w_status != "ok":
                warmup_failures += 1
                print(f"  UYARI: ısınma isteği {i}: LLM durumu '{w_status}'")
        except (requests.RequestException, ValueError) as exc:
            warmup_failures += 1
            print(f"  UYARI: ısınma isteği {i} başarısız: {exc}")
    if warmup_failures:
        print(f"UYARI: {warmup_failures} ısınma isteği başarısız oldu; ölçüm sonuçlarını dikkatle değerlendirin.")

    print(f"{len(image_items)} görüntü için uçtan uca (E2E) test başlatılıyor...")
    records = []
    cam_checkpoint = ""
    try:
        for idx, (rel_path, img_path, view) in enumerate(image_items):
            with open(img_path, "rb") as f:
                img_bytes = f.read()

            t0 = time.perf_counter()
            try:
                resp = requests.post(
                    predict_endpoint,
                    files={"file": (os.path.basename(img_path), img_bytes, "image/jpeg")},
                    params={**params, "view": view},
                    timeout=timeout_s,
                )
                t1 = time.perf_counter()
                resp.raise_for_status()
                response_bytes = len(resp.content)
                data = resp.json()
            except (requests.RequestException, ValueError) as exc:
                t1 = time.perf_counter()
                print(f"  HATA: görüntü {idx} ({rel_path}) başarısız: {exc}")
                records.append({
                    "image_idx": idx,
                    "client_e2e_ms": round((t1 - t0) * 1000.0, 2),
                    "network_overhead_ms": None,
                    "server_total_ms": None,
                    "preprocess_ms": None,
                    "inference_ms": None,
                    "postprocess_ms": None,
                    "llm_latency_ms": None,
                    "gradcam_ms": None,
                    "encode_ms": None,
                    "llm_ms": None,
                    "ok": False,
                    "error": str(exc)[:200],
                    "llm_status": "",
                    "image_path": rel_path,
                    "view": view,
                    "response_bytes": None,
                    "llm_chars": None,
                })
                continue

            timing = data.get("timing_ms", {})
            client_e2e_ms = (t1 - t0) * 1000.0
            server_total_ms = float(timing.get("total_server_ms", 0.0))
            network_ms = max(0.0, client_e2e_ms - server_total_ms)

            llm_info = data.get("clinical_report", {})
            llm_ms = float(llm_info.get("latency_ms", 0.0)) if isinstance(llm_info, dict) else 0.0
            llm_status = _llm_status(data, generate_report)
            cam_checkpoint = data.get("gradcam_checkpoint") or cam_checkpoint
            if generate_report and llm_status != "ok":
                print(f"  UYARI: görüntü {idx}: LLM durumu '{llm_status}' "
                      f"({llm_info.get('error', '') if isinstance(llm_info, dict) else ''})")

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
                "ok": True,
                "error": "",
                "llm_status": llm_status,
                "image_path": rel_path,
                "view": view,
                "response_bytes": response_bytes,
                "llm_chars": _llm_chars(data) if generate_report else None,
            })

            if save_responses:
                # Süre ölçümü bittikten sonra, satır satır yazılır: test yarıda kalırsa kayıtlar korunur
                os.makedirs(os.path.dirname(save_responses) or ".", exist_ok=True)
                saved = {k: v for k, v in data.items() if k != "gradcam_image"}
                with open(save_responses, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"image": rel_path, "result": saved}, ensure_ascii=False) + "\n")
    except KeyboardInterrupt:
        print(f"\nKullanıcı tarafından durduruldu; {len(records)} kayıt yazılıyor.")

    if not records:
        raise RuntimeError("Hiç ölçüm kaydı alınamadı.")

    os.makedirs("results", exist_ok=True)
    with open(detail_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    ok_records = [r for r in records if r["ok"]]
    failed_requests = len(records) - len(ok_records)
    # LLM istatistikleri yalnızca başarılı (status == "ok") raporlardan hesaplanır
    llm_ok_records = [r for r in ok_records if r["llm_status"] == "ok"] if generate_report else ok_records
    llm_failures = (len(ok_records) - len(llm_ok_records)) if generate_report else 0

    def stats(col: str, rows: list):
        if not rows:
            return None, None, None
        arr = np.array([r[col] for r in rows], dtype=float)
        return round(float(np.mean(arr)), 2), round(float(np.percentile(arr, 50)), 2), round(float(np.percentile(arr, 95)), 2)

    e2e_mean, e2e_p50, e2e_p95 = stats("client_e2e_ms", ok_records)
    net_mean, net_p50, _ = stats("network_overhead_ms", ok_records)
    srv_mean, srv_p50, _ = stats("server_total_ms", ok_records)
    inf_mean, inf_p50, _ = stats("inference_ms", ok_records)
    llm_mean, _, _ = stats("llm_latency_ms", llm_ok_records)
    cam_mean, _, _ = stats("gradcam_ms", ok_records)
    enc_mean, _, _ = stats("encode_ms", ok_records)
    bytes_mean, bytes_p50, _ = stats("response_bytes", ok_records)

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
        "effective_throughput_rps": round(1000.0 / e2e_mean, 2) if e2e_mean else 0.0,
        "gradcam_format": gradcam_format if include_gradcam else "",
        "gradcam_mean_ms": cam_mean,
        "encode_mean_ms": enc_mean,
        "failed_requests": failed_requests,
        "llm_failures": llm_failures,
        "frontal_count": sum(1 for r in records if r["view"] == "frontal"),
        "lateral_count": sum(1 for r in records if r["view"] == "lateral"),
        "response_bytes_mean": bytes_mean,
        "response_bytes_p50": bytes_p50,
        "server_ort_version": health_info.get("ort_version", ""),
        "server_intra_op_threads": health_info.get("intra_op_threads", ""),
        "gradcam_checkpoint": cam_checkpoint if include_gradcam else "",
    }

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
    if failed_requests or llm_failures:
        print(f"UYARI: {failed_requests} istek başarısız, {llm_failures} LLM raporu başarısız; "
              "bu satırlar ortalamalara dahil edilmedi.")
    print(f"Detaylı kayıtlar : {detail_csv}")
    print(f"Özet tablo       : {summary_csv}")
    if not (use_remote_thermal and remote_report_throttled(base_url)):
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
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="Per-request HTTP timeout in seconds (use ~180 with --report)")
    parser.add_argument("--remote-thermal", action="store_true",
                        help="Wait for server-side (/thermal) cooldown instead of the local CPU (remote RPi server)")
    parser.add_argument("--save-responses", default="",
                        help="Save /predict responses (without the heatmap) as .jsonl for scripts/validate_llm_reports.py")
    args = parser.parse_args()
    if args.save_responses and not args.save_responses.endswith(".jsonl"):
        parser.error("--save-responses dosyası .jsonl uzantılı olmalıdır.")

    run_e2e_benchmark(
        api_url=args.url,
        data_root=args.data_root,
        tag=args.tag,
        warmup_runs=args.warmup,
        max_images=args.max_images,
        include_gradcam=args.gradcam,
        generate_report=args.report,
        gradcam_format=args.gradcam_format,
        timeout_s=args.timeout,
        remote_thermal=args.remote_thermal,
        save_responses=args.save_responses,
    )
