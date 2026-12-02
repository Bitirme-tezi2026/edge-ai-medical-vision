import argparse
import csv
import glob
import os
import time
import numpy as np
import torch
import onnxruntime as ort
import psutil
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms

from src.dataset import CheXpertDataset, CHEXPERT_14_CLASSES
from src.thermal import report_throttled, wait_for_cooldown


def get_eval_dataloader(csv_path: str, root_dir: str) -> DataLoader:
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = CheXpertDataset(csv_file=csv_path, root_dir=root_dir, transform=val_transform)
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)


def preload_dataset(loader: DataLoader):
    """Preloads validation tensors into RAM so disk I/O never skews pure inference latency."""
    images_list = []
    targets_list = []
    for img, target in loader:
        images_list.append(img.numpy().astype(np.float32))
        targets_list.append(target.numpy())
    return images_list, np.vstack(targets_list)


def select_providers(device_flag: str):
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    available = ort.get_available_providers()
    if device_flag in ("auto", "cuda") and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def compute_chexpert_metrics(all_targets: np.ndarray, all_probs: np.ndarray):
    """Matches evaluate.py exactly: per-class AUROC + optimal threshold F1 sweep."""
    auc_list = []
    best_f1_list = []
    thresholds_to_test = np.arange(0.1, 0.9, 0.02)

    for i, _ in enumerate(CHEXPERT_14_CLASSES):
        y_true = all_targets[:, i]
        y_pred_prob = all_probs[:, i]

        if len(np.unique(y_true)) > 1:
            auc_list.append(roc_auc_score(y_true, y_pred_prob))

        best_f1 = 0.0
        for th in thresholds_to_test:
            y_pred_bin = (y_pred_prob >= th).astype(int)
            f1 = f1_score(y_true, y_pred_bin, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
        best_f1_list.append(best_f1)

    mean_auc = float(np.mean(auc_list)) if auc_list else 0.0
    mean_opt_f1 = float(np.mean(best_f1_list))
    fixed_macro_f1 = float(f1_score((all_targets >= 0.5).astype(int), (all_probs >= 0.5).astype(int), average="macro", zero_division=0))
    return mean_auc, mean_opt_f1, fixed_macro_f1


def benchmark_model(onnx_path: str, images_list: list, all_targets: np.ndarray, providers: list, warmup_runs: int = 10):
    process = psutil.Process(os.getpid())
    ram_before_mb = process.memory_info().rss / (1024 * 1024)

    session = ort.InferenceSession(onnx_path, providers=providers)
    active_provider = session.get_providers()[0]
    input_name = session.get_inputs()[0].name

    # Warm-up passes (excluded from timing)
    for i in range(min(warmup_runs, len(images_list))):
        session.run(None, {input_name: images_list[i]})

    # Timed single-image forward passes
    latencies_ms = []
    all_logits = []
    for img_np in images_list:
        t0 = time.perf_counter()
        logits = session.run(None, {input_name: img_np})[0]
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
        all_logits.append(logits[0])

    ram_after_mb = process.memory_info().rss / (1024 * 1024)
    ram_delta_mb = max(0.0, ram_after_mb - ram_before_mb)

    logits_arr = np.vstack(all_logits)
    all_probs = 1.0 / (1.0 + np.exp(-logits_arr))
    mean_auc, mean_opt_f1, fixed_macro_f1 = compute_chexpert_metrics(all_targets, all_probs)

    lat_arr = np.array(latencies_ms)
    mean_ms = float(np.mean(lat_arr))
    p50_ms = float(np.percentile(lat_arr, 50))
    p95_ms = float(np.percentile(lat_arr, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

    del session

    return {
        "model": os.path.basename(onnx_path),
        "provider": active_provider,
        "size_mb": round(size_mb, 2),
        "mean_auroc": round(mean_auc, 4),
        "mean_opt_f1": round(mean_opt_f1, 4),
        "f1_at_05": round(fixed_macro_f1, 4),
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(p50_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "fps": round(fps, 1),
        "process_ram_mb": round(ram_after_mb, 1),
        "model_ram_delta_mb": round(ram_delta_mb, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Offline ONNX Benchmark for CheXpert DenseNet-121")
    parser.add_argument("--weights-dir", default="weights", help="Directory containing .onnx models")
    parser.add_argument("--data-root", default=r"E:\Kaggle-VeriSeti-Tez", help="CheXpert dataset root directory")
    parser.add_argument("--csv", default="", help="Path to valid.csv (defaults to <data-root>/valid.csv)")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Execution provider")
    parser.add_argument("--tag", default="rtx3080", help="Hardware label for output CSV filename")
    args = parser.parse_args()

    csv_path = args.csv if args.csv else os.path.join(args.data_root, "valid.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Validation CSV not found: {csv_path}")

    onnx_files = glob.glob(os.path.join(args.weights_dir, "*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx files found in {args.weights_dir}")
    # Run smallest models first (thermal fairness on Raspberry Pi); ties broken by name
    onnx_files.sort(key=lambda p: (os.path.getsize(p), os.path.basename(p)))

    providers = select_providers(args.device)
    print(f"Hardware Tag : {args.tag}")
    print(f"ORT Providers: {providers}")
    print(f"Valid CSV    : {csv_path}")

    loader = get_eval_dataloader(csv_path, args.data_root)
    print(f"Preloading {len(loader)} validation images into RAM...")
    images_list, all_targets = preload_dataset(loader)

    results = []
    header = (
        f"{'Model':<28} | {'Size(MB)':>8} | {'AUROC':>7} | {'OptF1':>7} | "
        f"{'p50(ms)':>8} | {'p95(ms)':>8} | {'FPS':>6} | {'RAM(MB)':>8}"
    )
    print("\n" + header)
    print("-" * len(header))

    for onnx_path in onnx_files:
        wait_for_cooldown(os.path.basename(onnx_path))
        row = benchmark_model(onnx_path, images_list, all_targets, providers)
        results.append(row)
        print(
            f"{row['model']:<28} | {row['size_mb']:>8.2f} | {row['mean_auroc']:>7.4f} | {row['mean_opt_f1']:>7.4f} | "
            f"{row['p50_ms']:>8.2f} | {row['p95_ms']:>8.2f} | {row['fps']:>6.1f} | {row['process_ram_mb']:>8.1f}"
        )

    # Keep CSV row order by model name, matching previously committed result files
    results.sort(key=lambda r: r["model"])

    os.makedirs("results", exist_ok=True)
    out_csv = os.path.join("results", f"offline_benchmark_{args.tag}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved full benchmark table to {out_csv}")
    report_throttled()


if __name__ == "__main__":
    main()