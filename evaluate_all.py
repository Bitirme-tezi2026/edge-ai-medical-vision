import argparse
import csv
import glob
import os
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms

from evaluate import predict_onnx, resolve_data_root
from src.dataset import CHEXPERT_14_CLASSES, CheXpertDataset

# CheXpert yarışmasının 5 ana değerlendirme sınıfı
CHEXPERT_5_CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]

# Beklenen model sırası: baseline, structured 20/40/60, unstructured 20/40/60
EXPECTED_PRUNED = [f"{kind}_{ratio}.onnx" for kind in ("structured", "unstructured") for ratio in (20, 40, 60)]


def compute_metrics(all_targets: np.ndarray, all_probs: np.ndarray) -> dict:
    """evaluate.py ile birebir aynı metrik tanımları (AUROC + optimal F1 eşik taraması)."""
    per_class_auc = {}
    best_f1_list = []
    thresholds_to_test = np.arange(0.10, 0.90, 0.02)

    for i, class_name in enumerate(CHEXPERT_14_CLASSES):
        y_true = all_targets[:, i]
        y_pred_prob = all_probs[:, i]

        if len(np.unique(y_true)) > 1:
            per_class_auc[class_name] = float(roc_auc_score(y_true, y_pred_prob))
        else:
            per_class_auc[class_name] = None

        best_f1 = 0.0
        for th in thresholds_to_test:
            f1 = f1_score(y_true, (y_pred_prob >= th).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
        best_f1_list.append(best_f1)

    defined = [v for v in per_class_auc.values() if v is not None]
    top5 = [per_class_auc[c] for c in CHEXPERT_5_CLASSES if per_class_auc[c] is not None]

    return {
        "per_class_auc": per_class_auc,
        "mean_auroc": float(np.mean(defined)) if defined else 0.0,
        "chexpert5_mean_auroc": float(np.mean(top5)) if top5 else 0.0,
        "mean_opt_f1": float(np.mean(best_f1_list)),
    }


def collect_models(weights_dir: str, baseline_name: str) -> list[str]:
    baseline_path = os.path.join(weights_dir, baseline_name)
    if not os.path.exists(baseline_path):
        raise FileNotFoundError(f"Baz model bulunamadı (delta_auroc için gerekli): {baseline_path}")

    found = {os.path.basename(p) for p in glob.glob(os.path.join(weights_dir, "*.onnx"))}
    missing = [name for name in EXPECTED_PRUNED if name not in found]
    if missing:
        print(f"[UYARI] Beklenen budanmış modeller eksik: {', '.join(missing)}")

    ordered = [baseline_name] + [n for n in EXPECTED_PRUNED if n in found]
    extras = sorted(found - set(ordered))
    return [os.path.join(weights_dir, n) for n in ordered + extras]


def main():
    parser = argparse.ArgumentParser(
        description="Tüm ONNX modellerini değerlendir (thresholds.json dosyasına yazmaz)"
    )
    parser.add_argument("--weights-dir", default="weights", help=".onnx modellerinin bulunduğu klasör")
    parser.add_argument("--data-root", default="", help="CheXpert veri seti klasörü")
    parser.add_argument("--output-dir", default="results", help="CSV çıktı klasörü")
    parser.add_argument("--baseline", default="baseline_densenet121.onnx", help="Baz model dosya adı")
    args = parser.parse_args()

    resolved_root = resolve_data_root(args.data_root)
    valid_csv = os.path.join(resolved_root, "valid.csv")
    if not os.path.exists(valid_csv):
        raise FileNotFoundError(f"valid.csv bulunamadı: {valid_csv}")

    model_paths = collect_models(args.weights_dir, args.baseline)

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_dataset = CheXpertDataset(valid_csv, resolved_root, transform=val_transform)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    print(f"Doğrulama görüntü sayısı: {len(val_dataset)} | Model sayısı: {len(model_paths)}")

    summary_rows = []
    per_class_rows = []
    baseline_auc = None

    for path in model_paths:
        name = os.path.basename(path)
        print(f"\nModel değerlendiriliyor: {name}")
        all_probs, all_targets = predict_onnx(path, val_loader)
        m = compute_metrics(all_targets, all_probs)

        if baseline_auc is None:
            baseline_auc = m["mean_auroc"]

        summary_rows.append({
            "model": name,
            "size_mb": round(os.path.getsize(path) / (1024 * 1024), 2),
            "mean_auroc": round(m["mean_auroc"], 4),
            "delta_auroc": round(m["mean_auroc"] - baseline_auc, 4),
            "chexpert5_mean_auroc": round(m["chexpert5_mean_auroc"], 4),
            "mean_opt_f1": round(m["mean_opt_f1"], 4),
        })
        per_class_rows.append({
            "model": name,
            **{c: ("" if v is None else round(v, 4)) for c, v in m["per_class_auc"].items()},
        })

    os.makedirs(args.output_dir, exist_ok=True)
    summary_csv = os.path.join(args.output_dir, "accuracy_summary.csv")
    per_class_csv = os.path.join(args.output_dir, "per_class_auroc.csv")

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    with open(per_class_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model"] + CHEXPERT_14_CLASSES)
        writer.writeheader()
        writer.writerows(per_class_rows)

    header = f"{'Model':<28} | {'Boyut(MB)':>9} | {'AUROC':>7} | {'dAUROC':>8} | {'Top5 AUROC':>10} | {'OptF1':>7}"
    print("\n" + header)
    print("-" * len(header))
    for r in summary_rows:
        print(
            f"{r['model']:<28} | {r['size_mb']:>9.2f} | {r['mean_auroc']:>7.4f} | {r['delta_auroc']:>+8.4f} | "
            f"{r['chexpert5_mean_auroc']:>10.4f} | {r['mean_opt_f1']:>7.4f}"
        )

    print(f"\nÖzet tablo        : {summary_csv}")
    print(f"Sınıf bazlı AUROC : {per_class_csv}")


if __name__ == "__main__":
    main()
