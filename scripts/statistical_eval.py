"""İstatistiksel değerlendirme (yeniden eğitim yok): mevcut ONNX modelleri valid.csv üzerinde çalıştırılır.

Çıktılar (--output-dir):
  stats_summary.csv   : model başına CheXpert-5 ortalama AUROC (birincil metrik), 13 sınıf ortalama AUROC,
                        hasta düzeyinde bootstrap %95 GA, baseline'a göre fark + GA + bootstrap p-değeri,
                        ortalama ECE ve in-sample "oracle" Optimal F1
  per_class.csv       : sınıf başına pozitif sayısı, AUROC + %95 GA, baseline'a karşı DeLong p-değeri, ECE
  reliability_bins.csv: CheXpert-5 sınıfları birleştirilmiş güvenilirlik (reliability) diyagramı verisi
  notes.txt           : yöntem ve yorum uyarıları

Kullanım:
  python scripts/statistical_eval.py --data-root <veri_kökü> --output-dir results/stats
"""
import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.classes import CHEXPERT_14_CLASSES, CHEXPERT_5_CLASSES  # noqa: E402
from src.paths import resolve_data_root  # noqa: E402

N_ECE_BINS = 15
F1_SWEEP = np.arange(0.10, 0.90, 0.02)
# Bu sayıdan az pozitifi olan sınıflarda bootstrap GA anlamsızdır (ör. tek pozitif yalnızca 0 veya k kez
# örneklenir); GA raporlanmaz ve sınıf low_support olarak işaretlenir.
MIN_POSITIVES_FOR_CI = 5
LOW_SUPPORT_POSITIVES = 10


# ----------------- METRİKLER ----------------- #

def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney U ile AUROC (bağlar için ortalama sıra). Tek sınıf varsa NaN."""
    pos = y >= 0.5
    n1 = int(pos.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def delong_paired_pvalue(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> float:
    """Eşleştirilmiş iki AUROC için DeLong testi (Sun & Xu, 2014 hızlı algoritması). İki taraflı p."""
    pos = y >= 0.5
    m, n = int(pos.sum()), int((~pos).sum())
    if m < 2 or n < 2:
        return float("nan")
    preds = np.vstack([s1, s2])
    x, yy = preds[:, pos], preds[:, ~pos]
    tx = np.vstack([rankdata(r) for r in x])
    ty = np.vstack([rankdata(r) for r in yy])
    tz = np.vstack([rankdata(r) for r in np.hstack([x, yy])])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return 1.0 if np.isclose(aucs[0], aucs[1]) else 0.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(2 * norm.sf(abs(z)))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = N_ECE_BINS) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = N_ECE_BINS) -> list[dict]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        rows.append({
            "bin_lo": round(edges[b], 4), "bin_hi": round(edges[b + 1], 4), "count": int(mask.sum()),
            "mean_confidence": round(float(p[mask].mean()), 4) if mask.any() else "",
            "observed_frequency": round(float(y[mask].mean()), 4) if mask.any() else "",
        })
    return rows


def oracle_f1(y: np.ndarray, p: np.ndarray) -> float:
    """evaluate.py ile aynı eşik taraması; aynı kümede seçildiği için iyimser (oracle) F1."""
    best = 0.0
    pos = y >= 0.5
    for th in F1_SWEEP:
        pred = p >= th
        tp = int((pred & pos).sum())
        fp = int((pred & ~pos).sum())
        fn = int((~pred & pos).sum())
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom else 0.0
        best = max(best, f1)
    return best


def per_class_aucs(targets: np.ndarray, probs: np.ndarray, idx: np.ndarray = None) -> np.ndarray:
    if idx is not None:
        targets, probs = targets[idx], probs[idx]
    return np.array([fast_auc(targets[:, c], probs[:, c]) for c in range(targets.shape[1])])


def summary_metrics(aucs: np.ndarray, defined_mask: np.ndarray) -> tuple[float, float]:
    c5 = [CHEXPERT_14_CLASSES.index(c) for c in CHEXPERT_5_CLASSES]
    return float(np.nanmean(aucs[c5])), float(np.nanmean(aucs[defined_mask]))


# ----------------- VERİ / TAHMİN ----------------- #

def patient_ids_from_csv(valid_csv: str) -> np.ndarray:
    df = pd.read_csv(valid_csv)
    # CheXpert-v1.0-small/valid/patient64541/study1/view1_frontal.jpg -> patient64541
    return df["Path"].str.replace("CheXpert-v1.0-small/", "", regex=False).str.split("/").str[1].to_numpy()


def collect_predictions(model_paths: list[str], data_root: str) -> tuple[dict, np.ndarray]:
    from torch.utils.data import DataLoader
    from torchvision import transforms

    from evaluate import predict_onnx
    from src.dataset import CheXpertDataset

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = CheXpertDataset(os.path.join(data_root, "valid.csv"), data_root, transform=tf)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    probs, targets = {}, None
    for path in model_paths:
        print(f"Tahminler alınıyor: {os.path.basename(path)}")
        p, t = predict_onnx(path, loader)
        probs[os.path.basename(path)] = p
        targets = t
    return probs, targets


# ----------------- ANA AKIŞ ----------------- #

def main():
    parser = argparse.ArgumentParser(description="Bootstrap GA, DeLong ve ECE ile istatistiksel model karşılaştırması")
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--data-root", default="", help="Veri kökü (varsayılan: $CHEXPERT_DATA_ROOT veya ./data)")
    parser.add_argument("--baseline", default="baseline_densenet121.onnx")
    parser.add_argument("--models", nargs="*", default=None, help="Yalnızca bu .onnx dosya adları (varsayılan: hepsi)")
    parser.add_argument("--n-boot", type=int, default=1000, help="Hasta düzeyinde bootstrap örnek sayısı")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--probs-cache", default="", help="Tahminleri .npz olarak sakla/yeniden kullan")
    parser.add_argument("--output-dir", default=os.path.join("results", "stats"))
    args = parser.parse_args()

    data_root = resolve_data_root(args.data_root)
    valid_csv = os.path.join(data_root, "valid.csv")
    if not os.path.exists(valid_csv):
        raise FileNotFoundError(f"valid.csv bulunamadı: {valid_csv}")

    if args.probs_cache and os.path.exists(args.probs_cache):
        cache = np.load(args.probs_cache, allow_pickle=False)
        targets = cache["__targets__"]
        probs = {k: cache[k] for k in cache.files if k != "__targets__"}
        print(f"Tahminler önbellekten okundu: {args.probs_cache}")
    else:
        names = args.models or sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.weights_dir, "*.onnx")))
        if args.baseline not in names:
            names = [args.baseline] + names
        paths = [os.path.join(args.weights_dir, n) for n in names]
        probs, targets = collect_predictions(paths, data_root)
        if args.probs_cache:
            np.savez(args.probs_cache, __targets__=targets, **probs)

    if args.baseline not in probs:
        raise ValueError(f"Baseline tahminleri yok: {args.baseline}")
    model_names = [args.baseline] + sorted(k for k in probs if k != args.baseline)

    patients = patient_ids_from_csv(valid_csv)
    if len(patients) != len(targets):
        raise ValueError("valid.csv satır sayısı ile tahmin sayısı uyuşmuyor.")
    uniq = np.unique(patients)
    patient_rows = [np.where(patients == pid)[0] for pid in uniq]
    positives = (targets >= 0.5).sum(axis=0).astype(int)
    defined = (positives > 0) & (positives < len(targets))

    # Nokta tahminleri
    point = {m: per_class_aucs(targets, probs[m]) for m in model_names}

    # Hasta düzeyinde (kümelenmiş) bootstrap: tüm modeller aynı yeniden örneklemleri kullanır (eşleştirilmiş)
    rng = np.random.default_rng(args.seed)
    boot_c5 = {m: np.empty(args.n_boot) for m in model_names}
    boot_13 = {m: np.empty(args.n_boot) for m in model_names}
    boot_cls = {m: np.empty((args.n_boot, len(CHEXPERT_14_CLASSES))) for m in model_names}
    print(f"{args.n_boot} hasta düzeyinde bootstrap örneği ({len(uniq)} hasta, {len(targets)} görüntü)...")
    for b in range(args.n_boot):
        sample = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([patient_rows[i] for i in sample])
        for m in model_names:
            aucs = per_class_aucs(targets, probs[m], idx)
            boot_cls[m][b] = aucs
            boot_c5[m][b], boot_13[m][b] = summary_metrics(aucs, defined)

    def ci(arr):
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        return round(float(lo), 4), round(float(hi), 4)

    def boot_p(delta):
        d = delta[~np.isnan(delta)]
        if len(d) == 0:
            return float("nan")
        return round(float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), 4)

    os.makedirs(args.output_dir, exist_ok=True)
    summary_rows, class_rows, rel_rows = [], [], []
    c5_idx = [CHEXPERT_14_CLASSES.index(c) for c in CHEXPERT_5_CLASSES]
    for m in model_names:
        c5, m13 = summary_metrics(point[m], defined)
        d5 = boot_c5[m] - boot_c5[args.baseline]
        d13 = boot_13[m] - boot_13[args.baseline]
        b5, b13 = summary_metrics(point[args.baseline], defined)
        eces = [expected_calibration_error(targets[:, c], probs[m][:, c]) for c in range(len(CHEXPERT_14_CLASSES))]
        f1s = [oracle_f1(targets[:, c], probs[m][:, c]) for c in range(len(CHEXPERT_14_CLASSES))]
        summary_rows.append({
            "model": m,
            "chexpert5_auroc": round(c5, 4), "chexpert5_ci_lo": ci(boot_c5[m])[0], "chexpert5_ci_hi": ci(boot_c5[m])[1],
            "chexpert5_delta_vs_baseline": round(c5 - b5, 4),
            "chexpert5_delta_ci_lo": ci(d5)[0] if m != args.baseline else 0.0,
            "chexpert5_delta_ci_hi": ci(d5)[1] if m != args.baseline else 0.0,
            "chexpert5_boot_p": boot_p(d5) if m != args.baseline else "",
            "mean13_auroc": round(m13, 4), "mean13_ci_lo": ci(boot_13[m])[0], "mean13_ci_hi": ci(boot_13[m])[1],
            "mean13_delta_vs_baseline": round(m13 - b13, 4),
            "mean13_delta_ci_lo": ci(d13)[0] if m != args.baseline else 0.0,
            "mean13_delta_ci_hi": ci(d13)[1] if m != args.baseline else 0.0,
            "mean13_boot_p": boot_p(d13) if m != args.baseline else "",
            "mean_ece_14": round(float(np.mean(eces)), 4),
            "chexpert5_mean_ece": round(float(np.mean([eces[i] for i in c5_idx])), 4),
            "oracle_mean_f1_in_sample": round(float(np.mean(f1s)), 4),
            "n_images": len(targets), "n_patients": len(uniq), "n_boot": args.n_boot,
        })
        for ci_idx, cls in enumerate(CHEXPERT_14_CLASSES):
            lo, hi = (ci(boot_cls[m][:, ci_idx])
                      if defined[ci_idx] and positives[ci_idx] >= MIN_POSITIVES_FOR_CI else ("", ""))
            p_delong = (
                delong_paired_pvalue(targets[:, ci_idx], probs[m][:, ci_idx], probs[args.baseline][:, ci_idx])
                if m != args.baseline and defined[ci_idx] else float("nan")
            )
            class_rows.append({
                "model": m, "class": cls, "positives": int(positives[ci_idx]),
                "auroc": "" if np.isnan(point[m][ci_idx]) else round(float(point[m][ci_idx]), 4),
                "ci_lo": lo, "ci_hi": hi,
                "delong_p_vs_baseline": "" if np.isnan(p_delong) else round(p_delong, 4),
                "ece": round(eces[ci_idx], 4),
                "low_support": bool(positives[ci_idx] < LOW_SUPPORT_POSITIVES),
            })
        y5 = targets[:, c5_idx].ravel()
        p5 = probs[m][:, c5_idx].ravel()
        for r in reliability_bins(y5, p5):
            rel_rows.append({"model": m, **r})

    def write(name, rows):
        path = os.path.join(args.output_dir, name)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return path

    write("stats_summary.csv", summary_rows)
    write("per_class.csv", class_rows)
    write("reliability_bins.csv", rel_rows)
    with open(os.path.join(args.output_dir, "notes.txt"), "w", encoding="utf-8") as f:
        f.write(
            "Yöntem notları\n"
            "- Birincil metrik: CheXpert-5 ortalama AUROC (Atelectasis, Cardiomegaly, Consolidation, Edema, "
            "Pleural Effusion). 13 sınıf ortalaması pozitifi olmayan Fracture'ı dışlar ve pozitif sayısı 1 olan "
            "Lung Lesion / Pleural Other sınıflarını içerdiğinden gürültülüdür.\n"
            f"- %95 GA: {args.n_boot} hasta düzeyinde (kümelenmiş) bootstrap; modeller aynı örneklemleri paylaşır "
            "(eşleştirilmiş fark GA'ları). Bootstrap p = 2*min(P(Δ<=0), P(Δ>=0)).\n"
            "- DeLong p-değerleri görüntü düzeyindedir (hasta kümelenmesini hesaba katmaz); pozitif < 2 ise hesaplanmaz.\n"
            f"- ECE: {N_ECE_BINS} eşit genişlikte kutu, sınıf başına.\n"
            "- Oracle F1 (in-sample): eşikler aynı valid.csv üzerinde seçildiği için iyimser bir üst sınırdır. "
            "Model seçimi (train.py, doğrulama kaybı), eşik kalibrasyonu ve raporlama aynı 234 görüntüyü kullanır; "
            "ayrı bir hold-out test kümesi yoktur.\n"
            f"- low_support=True: pozitif sayısı < {LOW_SUPPORT_POSITIVES}; sınıf bazlı AUROC yorumlanırken dikkat. "
            f"Pozitif sayısı < {MIN_POSITIVES_FOR_CI} olan sınıflarda sınıf bazlı GA raporlanmaz.\n"
        )
    print("\nCheXpert-5 AUROC [%95 GA] | Δ baseline [%95 GA] (p)")
    for r in summary_rows:
        print(f"  {r['model']:<28} {r['chexpert5_auroc']:.4f} [{r['chexpert5_ci_lo']:.4f}, {r['chexpert5_ci_hi']:.4f}] | "
              f"{r['chexpert5_delta_vs_baseline']:+.4f} [{r['chexpert5_delta_ci_lo']:+.4f}, {r['chexpert5_delta_ci_hi']:+.4f}] "
              f"(p={r['chexpert5_boot_p']})")
    print(f"\nÇıktılar: {args.output_dir}")


if __name__ == "__main__":
    main()
