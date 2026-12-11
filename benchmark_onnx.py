import argparse
import csv
import glob
import importlib.util
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import onnxruntime as ort
import psutil

from src.classes import CHEXPERT_14_CLASSES
from src.paths import resolve_data_root
from src.thermal import report_throttled, wait_for_cooldown

# Not: torch/torchvision/sklearn yalnızca ana süreçte (veri hazırlama ve metrikler) ve fonksiyon içinde
# import edilir. Her model, bu modülü yeniden import eden ayrı bir "spawn" alt sürecinde ölçülür; böylece
# alt süreçte torch yüklü olmaz ve tepe bellek (peak RSS) yalnızca ONNX Runtime + veri kümesini yansıtır.


def get_eval_dataloader(csv_path: str, root_dir: str, max_images: int = 0):
    from torch.utils.data import DataLoader, Subset
    from torchvision import transforms
    from src.dataset import CheXpertDataset

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = CheXpertDataset(csv_file=csv_path, root_dir=root_dir, transform=val_transform)
    if max_images > 0:
        dataset = Subset(dataset, range(min(max_images, len(dataset))))
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)


def preload_dataset(loader) -> tuple[np.ndarray, np.ndarray]:
    """Preloads validation tensors into RAM so disk I/O never skews pure inference latency."""
    images_list = []
    targets_list = []
    for img, target in loader:
        images_list.append(img.numpy().astype(np.float32))
        targets_list.append(target.numpy())
    return np.concatenate(images_list, axis=0), np.vstack(targets_list)


def _cuda_dll_dirs() -> list:
    """CUDA/cuDNN DLL dizinleri: torch\\lib ve site-packages\\nvidia\\*\\bin (torch import EDİLMEDEN bulunur)."""
    dirs = []
    spec = importlib.util.find_spec("torch")
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            torch_lib = os.path.join(loc, "lib")
            if os.path.isdir(torch_lib):
                dirs.append(torch_lib)
    site_dir = os.path.dirname(os.path.dirname(os.path.abspath(ort.__file__)))
    dirs.extend(d for d in glob.glob(os.path.join(site_dir, "nvidia", "*", "bin")) if os.path.isdir(d))
    return dirs


def _prepare_cuda_dlls() -> None:
    """InferenceSession oluşturulmadan önce CUDA/cuDNN DLL'lerini yükler (spawn alt süreçlerinde de gerekli)."""
    dll_dirs = _cuda_dll_dirs()
    if hasattr(os, "add_dll_directory"):
        for d in dll_dirs:
            try:
                os.add_dll_directory(d)
            except OSError as exc:
                print(f"UYARI: DLL dizini eklenemedi ({d}): {exc}")
        if dll_dirs:
            os.environ["PATH"] = os.pathsep.join(dll_dirs + [os.environ.get("PATH", "")])
    if hasattr(ort, "preload_dlls"):
        torch_lib = next((d for d in dll_dirs if os.path.basename(d) == "lib"), "")
        try:
            ort.preload_dlls(cuda=True, cudnn=True, directory=torch_lib)
        except TypeError:
            ort.preload_dlls()
        except Exception as exc:  # Nihai karar aktif sağlayıcı doğrulamasında verilir
            print(f"UYARI: ort.preload_dlls başarısız: {exc}")


def select_providers(device_flag: str):
    if device_flag == "cpu":
        return ["CPUExecutionProvider"]
    _prepare_cuda_dlls()
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device_flag == "cuda":
        raise RuntimeError(
            f"--device cuda istendi ancak CUDAExecutionProvider mevcut değil (sağlayıcılar: {available}). "
            "onnxruntime-gpu kurulu mu?"
        )
    print("UYARI: CUDAExecutionProvider kullanılamıyor; CPU ile devam ediliyor.")
    return ["CPUExecutionProvider"]


def compute_chexpert_metrics(all_targets: np.ndarray, all_probs: np.ndarray):
    """Matches evaluate.py exactly: per-class AUROC + optimal threshold F1 sweep."""
    from sklearn.metrics import f1_score, roc_auc_score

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


def _self_peak_rss_mb() -> float:
    """YALNIZCA çağıran sürecin tepe fiziksel belleği (MiB); worker içinde, dönüşten hemen önce çağrılır.

    Windows: peak_wset (bayt). Linux: /proc/self/status VmHWM (KiB); exec ile sıfırlanır. ru_maxrss ise
    execve sırasında eski bellek alanının (spawn'ı başlatan ana sürecin) tepesini devralır, bu yüzden her
    modelde aynı değeri verir. /proc okunamazsa ru_maxrss yedeğine düşülür. macOS: ru_maxrss (bayt).
    RUSAGE_CHILDREN hiçbir yerde kullanılmaz.
    """
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / (1024.0 * 1024.0)
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", encoding="ascii") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) / 1024.0
        except (OSError, ValueError, IndexError):
            pass
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    if sys.platform == "darwin":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    return psutil.Process().memory_info().rss / (1024.0 * 1024.0)


def _isolated_benchmark_worker(onnx_path: str, images_npy: str, providers: list, threads: int, warmup_runs: int,
                               require_cuda: bool = False) -> dict:
    """Ayrı (spawn) alt süreçte tek bir modeli ölçer; bellek ölçümü diğer modellerden etkilenmez."""
    # Spawn alt süreci ana süreçteki DLL yüklemesini devralmaz; CUDA DLL'leri burada, RSS ölçümünden önce yüklenir.
    if "CUDAExecutionProvider" in providers:
        _prepare_cuda_dlls()
    process = psutil.Process(os.getpid())
    images = np.load(images_npy)
    # Oturum/model yüklemesi öncesi temel RSS (yalnızca veri kümesi yüklüyken)
    baseline_rss_mb = process.memory_info().rss / (1024.0 * 1024.0)

    sess_options = ort.SessionOptions()
    if threads > 0:
        sess_options.intra_op_num_threads = threads
    session = ort.InferenceSession(onnx_path, sess_options=sess_options, providers=providers)
    active_provider = session.get_providers()[0]
    if require_cuda and active_provider != "CUDAExecutionProvider":
        raise RuntimeError(
            f"--device cuda istendi ancak aktif sağlayıcı {active_provider} ({onnx_path}); "
            "CUDA/cuDNN DLL'leri yüklenemedi."
        )
    input_name = session.get_inputs()[0].name

    # Warm-up passes (excluded from timing)
    for i in range(min(warmup_runs, len(images))):
        session.run(None, {input_name: images[i:i + 1]})

    # Timed single-image forward passes
    latencies_ms = []
    all_logits = []
    for i in range(len(images)):
        img_np = images[i:i + 1]
        t0 = time.perf_counter()
        logits = session.run(None, {input_name: img_np})[0]
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
        all_logits.append(logits[0])

    # Çıkıştan hemen önce bu sürecin kendi tepe belleği; fark da burada hesaplanıp IPC ile döndürülür
    process_ram_mb = _self_peak_rss_mb()
    return {
        "provider": active_provider,
        "latencies_ms": latencies_ms,
        "logits": np.vstack(all_logits),
        "baseline_rss_mb": baseline_rss_mb,
        "process_ram_mb": process_ram_mb,
        "model_ram_delta_mb": max(0.0, process_ram_mb - baseline_rss_mb),
    }


def benchmark_model(onnx_path: str, images_npy: str, all_targets: np.ndarray, providers: list,
                    threads: int = 0, warmup_runs: int = 10, require_cuda: bool = False) -> dict:
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
        res = pool.submit(_isolated_benchmark_worker, onnx_path, images_npy, providers, threads, warmup_runs,
                          require_cuda).result()

    all_probs = 1.0 / (1.0 + np.exp(-res["logits"]))
    mean_auc, mean_opt_f1, fixed_macro_f1 = compute_chexpert_metrics(all_targets, all_probs)

    lat_arr = np.array(res["latencies_ms"])
    mean_ms = float(np.mean(lat_arr))
    p50_ms = float(np.percentile(lat_arr, 50))
    p95_ms = float(np.percentile(lat_arr, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

    return {
        "model": os.path.basename(onnx_path),
        "provider": res["provider"],
        "size_mb": round(size_mb, 2),
        "mean_auroc": round(mean_auc, 4),
        "mean_opt_f1": round(mean_opt_f1, 4),
        "f1_at_05": round(fixed_macro_f1, 4),
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(p50_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "fps": round(fps, 1),
        # İzole alt sürecin kendi ölçtüğü tepe RSS'i (Linux: VmHWM, Windows: peak_wset); GPU belleği dahil değildir.
        "process_ram_mb": round(res["process_ram_mb"], 1),
        # Worker'da hesaplanan tepe RSS - oturum öncesi temel RSS: modelin/oturumun ek tepe belleği.
        "model_ram_delta_mb": round(res["model_ram_delta_mb"], 1),
        "ort_version": ort.__version__,
        "intra_op_threads": threads if threads > 0 else "auto",
        "ram_measurement": "isolated_subprocess_peak_rss",
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 1 Offline ONNX Benchmark for CheXpert DenseNet-121")
    parser.add_argument("--weights-dir", default="weights", help="Directory containing .onnx models")
    parser.add_argument("--data-root", default="", help="CheXpert dataset root (default: $CHEXPERT_DATA_ROOT or ./data)")
    parser.add_argument("--csv", default="", help="Path to valid.csv (defaults to <data-root>/valid.csv)")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Execution provider")
    parser.add_argument("--threads", type=int, default=0, help="ONNX Runtime intra_op_num_threads (0 = ORT default)")
    parser.add_argument("--warmup", type=int, default=10, help="Warm-up runs per model")
    parser.add_argument("--max-images", type=int, default=0, help="Limit validation images (0 = all; for smoke tests)")
    parser.add_argument("--tag", default="rtx3080", help="Hardware label for output CSV filename")
    args = parser.parse_args()

    data_root = resolve_data_root(args.data_root)
    csv_path = args.csv if args.csv else os.path.join(data_root, "valid.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Validation CSV not found: {csv_path}")

    onnx_files = glob.glob(os.path.join(args.weights_dir, "*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx files found in {args.weights_dir}")
    # Run smallest models first (thermal fairness on Raspberry Pi); ties broken by name
    onnx_files.sort(key=lambda p: (os.path.getsize(p), os.path.basename(p)))

    providers = select_providers(args.device)
    print(f"Hardware Tag : {args.tag}")
    print(f"ORT Providers: {providers} (onnxruntime {ort.__version__}, intra_op_threads={args.threads or 'auto'})")
    print(f"Valid CSV    : {csv_path}")

    loader = get_eval_dataloader(csv_path, data_root, args.max_images)
    print(f"Preloading {len(loader)} validation images into RAM...")
    images, all_targets = preload_dataset(loader)

    tmp_dir = tempfile.mkdtemp(prefix="chexpert_bench_")
    images_npy = os.path.join(tmp_dir, "images.npy")
    np.save(images_npy, images)
    del images

    results = []
    header = (
        f"{'Model':<28} | {'Size(MB)':>8} | {'AUROC':>7} | {'OptF1':>7} | "
        f"{'p50(ms)':>8} | {'p95(ms)':>8} | {'FPS':>6} | {'PeakRAM':>8} | {'dRAM':>7}"
    )
    print("\n" + header)
    print("-" * len(header))

    try:
        for onnx_path in onnx_files:
            wait_for_cooldown(os.path.basename(onnx_path))
            row = benchmark_model(onnx_path, images_npy, all_targets, providers, args.threads, args.warmup,
                                  require_cuda=(args.device == "cuda"))
            results.append(row)
            print(
                f"{row['model']:<28} | {row['size_mb']:>8.2f} | {row['mean_auroc']:>7.4f} | {row['mean_opt_f1']:>7.4f} | "
                f"{row['p50_ms']:>8.2f} | {row['p95_ms']:>8.2f} | {row['fps']:>6.1f} | "
                f"{row['process_ram_mb']:>8.1f} | {row['model_ram_delta_mb']:>7.1f}"
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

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
