"""CheXpert resmi test kümesinde (500 hasta, 668 görüntü) bağımsız değerlendirme; yeniden eğitim yok.

Veri: CheXlocalize indirmesi (Stanford AIMI). Kök klasörde CheXpert/{val,test}, CheXpert/{val,test}_labels.csv
ve CheXlocalize/gt_segmentations_test.json bulunur.

Test sonuçları görülmeden sabitlenen protokol:
  1. parity : Aynı 234 doğrulama görüntüsünün küçük (CheXpert-small) ve büyük sürümleri karşılaştırılır.
              Kabul: her modelde |Δ CheXpert-5 AUROC| <= 0.01 ve ortalama |Δ olasılık| <= 0.02.
              Kabul edilmezse test aşaması başlamaz.
  2. test   : Birincil soru, CheXpert-5 ortalama AUROC farkı (budanmış - baseline), hasta düzeyinde bootstrap.
              Önceden belirlenmiş tek ikincil soru: Pneumothorax AUROC farkı. Diğer sınıflar keşifseldir.
              Eşikler results/thresholds.json'dan aynen alınır; test kümesinde eşik veya model seçilmez.
  3. cam    : Radyoloğun işaretlediği bulgularda Grad-CAM (CAM >= 0.60) ile işaretin IoU'su ve CAM tepe
              noktasının işaretin içinde olup olmadığı. "Şans" sütunu, rastgele bir noktanın isabet
              olasılığıdır (işaretin görüntüdeki alan oranı).

Yalnızca özet sonuçlar yazılır: test etiketleri lisanslı olduğundan görüntü bazlı çıktı üretilmez.
Var olan çıktı dosyalarının üzerine yazılmaz.

Kullanım:
  python scripts/external_test_eval.py --stage parity --ext-root <chexlocalize_kökü> --data-root <veri_kökü>
  python scripts/external_test_eval.py --stage test --ext-root <chexlocalize_kökü>
  python scripts/external_test_eval.py --stage cam --ext-root <chexlocalize_kökü>
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.statistical_eval import delong_paired_pvalue, per_class_aucs  # noqa: E402
from src.cam_utils import CAM_HIGH_ACTIVATION, attach_gradcam_hook, gradcam_map, load_cam_model  # noqa: E402
from src.classes import CHEXPERT_14_CLASSES, CHEXPERT_5_CLASSES  # noqa: E402
from src.paths import resolve_data_root  # noqa: E402
from src.thresholds import load_threshold_config, thresholds_match_model  # noqa: E402

PARITY_MAX_AUROC_DELTA = 0.01
PARITY_MAX_MEAN_PROB_DELTA = 0.02
PRESPECIFIED_CLASS = "Pneumothorax"
MIN_POSITIVES_FOR_CI = 5
C5_IDX = [CHEXPERT_14_CLASSES.index(c) for c in CHEXPERT_5_CLASSES]
# CheXlocalize'daki bulgu adı -> bizim sınıf adımız (diğer adlar aynıdır)
SEGMENTATION_ALIASES = {"Airspace Opacity": "Lung Opacity"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ----------------- YARDIMCILAR ----------------- #

def load_image(path: str) -> np.ndarray:
    """Eğitim/değerlendirme ile aynı ön işleme: RGB, 224x224 (bilinear), ImageNet normalizasyonu, CHW."""
    from PIL import Image

    with Image.open(path) as img:
        small = img.convert("RGB").resize((224, 224), Image.BILINEAR)
    x = np.asarray(small, dtype=np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)


def load_images(paths: list[str], workers: int) -> np.ndarray:
    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(load_image, paths))).astype(np.float32)


def predict(onnx_path: str, images: np.ndarray, batch_size: int = 32) -> np.ndarray:
    import onnxruntime as ort

    wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(onnx_path, providers=[p for p in wanted if p in ort.get_available_providers()])
    logits = np.concatenate([
        session.run(["logits"], {"input": images[i:i + batch_size]})[0] for i in range(0, len(images), batch_size)
    ])
    return 1.0 / (1.0 + np.exp(-logits))


def decode_rle(rle: dict) -> np.ndarray:
    """COCO sıkıştırılmış RLE -> bool maske (pycocotools gerektirmez; sütun öncelikli sıra)."""
    counts, data, pos = [], rle["counts"].encode("ascii"), 0
    while pos < len(data):
        value, shift, more = 0, 0, True
        while more:
            c = data[pos] - 48
            value |= (c & 0x1F) << (5 * shift)
            more = bool(c & 0x20)
            pos += 1
            shift += 1
            if not more and (c & 0x10):
                value |= -1 << (5 * shift)
        if len(counts) > 2:
            value += counts[-2]
        counts.append(value)
    h, w = rle["size"]
    flat = np.repeat(np.arange(len(counts)) % 2 == 1, counts)
    if flat.size != h * w:
        raise ValueError(f"RLE uzunluğu ({flat.size}) maske boyutuyla ({h}x{w}) uyuşmuyor.")
    return flat.reshape((h, w), order="F")


def percentile_ci(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def bootstrap_p(delta: np.ndarray) -> float:
    d = delta[~np.isnan(delta)]
    return round(float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), 4)


def patient_groups(patients: np.ndarray) -> list[np.ndarray]:
    return [np.where(patients == pid)[0] for pid in np.unique(patients)]


def write_rows(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Yazıldı: {path}")


def require_new(output_dir: str, names: list[str]) -> list[str]:
    paths = [os.path.join(output_dir, n) for n in names]
    existing = [p for p in paths if os.path.exists(p)]
    if existing:
        sys.exit(f"Durduruldu: çıktı dosyası zaten var, üzerine yazılmaz: {existing}")
    return paths


# ----------------- AŞAMALAR ----------------- #

def run_parity(args) -> None:
    (out,) = require_new(args.output_dir, ["parity.csv"])
    root = resolve_data_root(args.data_root)
    df = pd.read_csv(os.path.join(root, "valid.csv"))
    rel = df["Path"].str.replace("CheXpert-v1.0-small/", "", regex=False)
    targets = df[CHEXPERT_14_CLASSES].fillna(0.0).to_numpy(dtype=float)
    small = load_images([os.path.join(root, p) for p in rel], args.workers)
    large = load_images([os.path.join(args.ext_root, "CheXpert", p.replace("valid/", "val/", 1)) for p in rel],
                        args.workers)
    rows = []
    for name in (args.baseline, args.pruned):
        path = os.path.join(args.weights_dir, name)
        p_small, p_large = predict(path, small), predict(path, large)
        a_small = float(per_class_aucs(targets, p_small)[C5_IDX].mean())
        a_large = float(per_class_aucs(targets, p_large)[C5_IDX].mean())
        diff = np.abs(p_small - p_large)
        rows.append({
            "model": name, "n_images": len(df),
            "chexpert5_auroc_small": round(a_small, 4), "chexpert5_auroc_large": round(a_large, 4),
            "auroc_delta": round(a_large - a_small, 4),
            "mean_abs_prob_delta": round(float(diff.mean()), 4), "max_abs_prob_delta": round(float(diff.max()), 4),
            "passed": bool(abs(a_large - a_small) <= PARITY_MAX_AUROC_DELTA
                           and diff.mean() <= PARITY_MAX_MEAN_PROB_DELTA),
        })
        print(rows[-1])
    write_rows(out, rows)


def run_test(args) -> None:
    parity_path = os.path.join(args.output_dir, "parity.csv")
    if not os.path.exists(parity_path) or not pd.read_csv(parity_path)["passed"].all():
        sys.exit("Durduruldu: boyut kontrolü (--stage parity) yapılmamış veya geçilememiş.")
    out_summary, out_class, out_thr = require_new(
        args.output_dir, ["stats_summary.csv", "per_class.csv", "fixed_thresholds.csv"])

    df = pd.read_csv(os.path.join(args.ext_root, "CheXpert", "test_labels.csv"))
    targets = df[CHEXPERT_14_CLASSES].to_numpy(dtype=float)
    groups = patient_groups(df["Path"].str.split("/").str[1].to_numpy())
    images = load_images([os.path.join(args.ext_root, "CheXpert", p) for p in df["Path"]], args.workers)
    probs = {m: predict(os.path.join(args.weights_dir, m), images) for m in (args.baseline, args.pruned)}
    point = {m: per_class_aucs(targets, p) for m, p in probs.items()}

    rng = np.random.default_rng(args.seed)
    boot = {m: np.empty((args.n_boot, len(CHEXPERT_14_CLASSES))) for m in probs}
    for b in range(args.n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), size=len(groups))])
        for m, p in probs.items():
            boot[m][b] = per_class_aucs(targets, p, idx)

    base, pruned = args.baseline, args.pruned
    summary = []
    for metric, cols in (("chexpert5", C5_IDX), ("mean14", list(range(len(CHEXPERT_14_CLASSES))))):
        b_base, b_pruned = np.nanmean(boot[base][:, cols], axis=1), np.nanmean(boot[pruned][:, cols], axis=1)
        delta = b_pruned - b_base
        summary.append({
            "metric": metric, "role": "birincil" if metric == "chexpert5" else "keşifsel",
            "baseline_auroc": round(float(point[base][cols].mean()), 4),
            "baseline_ci_lo": percentile_ci(b_base)[0], "baseline_ci_hi": percentile_ci(b_base)[1],
            "pruned_auroc": round(float(point[pruned][cols].mean()), 4),
            "pruned_ci_lo": percentile_ci(b_pruned)[0], "pruned_ci_hi": percentile_ci(b_pruned)[1],
            "delta": round(float(point[pruned][cols].mean() - point[base][cols].mean()), 4),
            "delta_ci_lo": percentile_ci(delta)[0], "delta_ci_hi": percentile_ci(delta)[1],
            "boot_p": bootstrap_p(delta),
            "n_images": len(df), "n_patients": len(groups), "n_boot": args.n_boot,
        })
        print(summary[-1])

    per_class = []
    for c, cls in enumerate(CHEXPERT_14_CLASSES):
        positives = int(targets[:, c].sum())
        delta = boot[pruned][:, c] - boot[base][:, c]
        enough = positives >= MIN_POSITIVES_FOR_CI
        per_class.append({
            "class": cls, "role": "önceden belirlenmiş" if cls == PRESPECIFIED_CLASS else "keşifsel",
            "positives": positives,
            "baseline_auroc": round(float(point[base][c]), 4), "pruned_auroc": round(float(point[pruned][c]), 4),
            "delta": round(float(point[pruned][c] - point[base][c]), 4),
            "delta_ci_lo": percentile_ci(delta)[0] if enough else "",
            "delta_ci_hi": percentile_ci(delta)[1] if enough else "",
            "boot_p": bootstrap_p(delta) if enough else "",
            "delong_p": round(delong_paired_pvalue(targets[:, c], probs[pruned][:, c], probs[base][:, c]), 4),
        })
        print(per_class[-1])

    config = load_threshold_config(args.thresholds)
    if not config["loaded"] or not thresholds_match_model(config, pruned):
        sys.exit(f"Durduruldu: eşik dosyası {pruned} modeline ait değil: {args.thresholds}")
    fixed = []
    for c, cls in enumerate(CHEXPERT_14_CLASSES):
        y, pred = targets[:, c] >= 0.5, probs[pruned][:, c] >= config["thresholds"][cls]
        tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
        fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
        fixed.append({
            "model": pruned, "class": cls, "threshold": config["thresholds"][cls],
            "calibrated": cls not in config["uncalibrated_classes"], "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": round(tp / (tp + fn), 4), "specificity": round(tn / (tn + fp), 4),
            "precision": round(tp / (tp + fp), 4) if tp + fp else "",
            "f1": round(2 * tp / (2 * tp + fp + fn), 4),
        })
    write_rows(out_summary, summary)
    write_rows(out_class, per_class)
    write_rows(out_thr, fixed)


def run_cam(args) -> None:
    import cv2
    import torch

    (out,) = require_new(args.output_dir, ["cam_vs_radiologist.csv"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {"baseline": load_cam_model(args.baseline_ckpt, device), "pruned": load_cam_model(args.pruned_ckpt, device)}
    hooks = {k: attach_gradcam_hook(m) for k, m in models.items()}
    with open(os.path.join(args.ext_root, "CheXlocalize", "gt_segmentations_test.json"), encoding="utf-8") as f:
        annotations = json.load(f)

    keys = sorted(annotations)
    paths = [os.path.join(args.ext_root, "CheXpert", "test", *k.split("_", 2)) + ".jpg" for k in keys]
    images = load_images(paths, args.workers)

    records = []
    for key, image in zip(keys, images):
        x = torch.from_numpy(image).unsqueeze(0).to(device)
        for finding, rle in annotations[key].items():
            mask = decode_rle(rle)
            area = float(mask.mean())
            if area == 0:
                continue  # radyolog bu bulguyu işaretlememiş
            cls = SEGMENTATION_ALIASES.get(finding, finding)
            record = {"patient": key.split("_")[0], "class": cls, "frontal": "frontal" in key, "area": area}
            h, w = mask.shape
            for name, model in models.items():
                cam = gradcam_map(model, hooks[name], x, CHEXPERT_14_CLASSES.index(cls))
                high = cv2.resize(cam, (w, h)) >= CAM_HIGH_ACTIVATION
                record[f"{name}_iou"] = float((high & mask).sum() / (high | mask).sum())
                # Tepe noktası: en yüksek CAM hücresinin merkezi. Haritası tamamen sıfırsa isabet yok sayılır.
                row, col = np.unravel_index(int(cam.argmax()), cam.shape)
                peak = mask[int((row + 0.5) / cam.shape[0] * h), int((col + 0.5) / cam.shape[1] * w)]
                record[f"{name}_hit"] = float(peak and cam.max() > 0)
            records.append(record)
    data = pd.DataFrame(records)
    print(f"{len(data)} işaretli bulgu, {data['patient'].nunique()} hasta")

    metrics = ["baseline_iou", "pruned_iou", "baseline_hit", "pruned_hit", "area"]
    classes = [c for c in CHEXPERT_14_CLASSES if c in set(data["class"])]
    rows = []
    for scope, part in (("tümü", data), ("frontal", data[data["frontal"]])):
        part = part.reset_index(drop=True)
        values = part[metrics].to_numpy()
        masks = {c: (part["class"] == c).to_numpy() for c in classes}
        groups = patient_groups(part["patient"].to_numpy())

        def class_means(idx):
            return np.array([
                values[idx][masks[c][idx]].mean(axis=0) if masks[c][idx].any() else np.full(len(metrics), np.nan)
                for c in classes
            ])

        point = class_means(np.arange(len(part)))
        rng = np.random.default_rng(args.seed)
        boot = np.stack([
            class_means(np.concatenate([groups[i] for i in rng.integers(0, len(groups), size=len(groups))]))
            for _ in range(args.n_boot)
        ])
        entries = [("MAKRO ORTALAMA", len(part), np.nanmean(point, axis=0), np.nanmean(boot, axis=1))]
        entries += [(c, int(masks[c].sum()), point[i], boot[:, i]) for i, c in enumerate(classes)]
        for label, n, p, b in entries:
            iou_delta, hit_delta = b[:, 1] - b[:, 0], b[:, 3] - b[:, 2]
            enough = n >= MIN_POSITIVES_FOR_CI
            rows.append({
                "scope": scope, "class": label, "n_annotations": n,
                "baseline_iou": round(float(p[0]), 4), "pruned_iou": round(float(p[1]), 4),
                "iou_delta": round(float(p[1] - p[0]), 4),
                "iou_delta_ci_lo": percentile_ci(iou_delta)[0] if enough else "",
                "iou_delta_ci_hi": percentile_ci(iou_delta)[1] if enough else "",
                "baseline_hit_rate": round(float(p[2]), 4), "pruned_hit_rate": round(float(p[3]), 4),
                "hit_delta": round(float(p[3] - p[2]), 4),
                "hit_delta_ci_lo": percentile_ci(hit_delta)[0] if enough else "",
                "hit_delta_ci_hi": percentile_ci(hit_delta)[1] if enough else "",
                "chance_hit_rate": round(float(p[4]), 4),
            })
    write_rows(out, rows)
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="CheXpert resmi test kümesinde bağımsız değerlendirme")
    parser.add_argument("--stage", choices=["parity", "test", "cam"], required=True)
    parser.add_argument("--ext-root", required=True, help="CheXpert/ ve CheXlocalize/ klasörlerini içeren kök")
    parser.add_argument("--data-root", default="", help="CheXpert-small kökü (yalnızca parity)")
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--baseline", default="baseline_densenet121.onnx")
    parser.add_argument("--pruned", default="structured_60.onnx")
    parser.add_argument("--baseline-ckpt", default=os.path.join("checkpoints", "best_densenet121.pth"))
    parser.add_argument("--pruned-ckpt", default=os.path.join("weights", "structured_60_full.pth"))
    parser.add_argument("--thresholds", default=os.path.join("results", "thresholds.json"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output-dir", default=os.path.join("results", "external_test"))
    args = parser.parse_args()
    {"parity": run_parity, "test": run_test, "cam": run_cam}[args.stage](args)


if __name__ == "__main__":
    main()
