"""Bulgu düzeyinde hata analizi: kaçırılan bulgular ve yanlış alarmlar budamadan mı kaynaklanıyor?

Temel model ile structured_60, veri setinin etiketleriyle iki kapsamda karşılaştırılır:
  - all: valid.csv'nin tamamı (234 görüntü)
  - llm30: v3 LLM raporlarının üretildiği 30 görüntü
Her model kendi Optimal-F1 eşikleriyle değerlendirilir (evaluate.py ile aynı tarama; in-sample, iyimser).
Çıktı yalnızca sınıf bazlı toplamları içerir; hasta/görüntü bazlı etiket yazılmaz.

Kullanım:
  python scripts/error_analysis.py --data-root <veri_kökü> --output results/error_analysis.csv
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmark_phase2 import preprocess_image  # noqa: E402
from src.classes import CHEXPERT_14_CLASSES  # noqa: E402
from src.paths import resolve_data_root  # noqa: E402

BASELINE, PRUNED = "baseline_densenet121.onnx", "structured_60.onnx"


def predict(model_path: str, inputs: list[np.ndarray]) -> np.ndarray:
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    logits = np.vstack([session.run(None, {"input": x})[0] for x in inputs])
    return 1.0 / (1.0 + np.exp(-logits))


def optimal_thresholds(y: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """evaluate.py ile aynı tarama: 0.10-0.88, 0.02 adım, ilk en yüksek F1; F1 > 0 yoksa 0.50."""
    out = []
    for i in range(y.shape[1]):
        best_f1, best_th = 0.0, 0.50
        for th in np.arange(0.10, 0.90, 0.02):
            f1 = f1_score(y[:, i], (probs[:, i] >= th).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_th = f1, float(round(th, 2))
        out.append(best_th)
    return np.array(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-class TP/FP/FN of baseline vs structured_60")
    parser.add_argument("--data-root", default="", help="CheXpert dataset directory")
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--thresholds", default=os.path.join("results", "thresholds.json"))
    parser.add_argument("--llm-responses", default=os.path.join("results", "dgxspark_llm_responses_v3.jsonl"))
    parser.add_argument("--output", required=True, help="CSV output (must not exist)")
    args = parser.parse_args()
    if os.path.exists(args.output):
        raise FileExistsError(f"Sonuç dosyası zaten var, üzerine yazılmaz: {args.output}")

    root = resolve_data_root(args.data_root)
    df = pd.read_csv(os.path.join(root, "valid.csv"))
    rel = df["Path"].str.replace("CheXpert-v1.0-small/", "", regex=False).tolist()
    labels = df[CHEXPERT_14_CLASSES].fillna(0.0).to_numpy(dtype=float)
    if not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError("valid.csv belirsiz (-1) etiket içeriyor; bu analiz yalnızca 0/1 etiketleri destekler.")
    y = labels.astype(int)
    inputs = [preprocess_image(os.path.join(root, p)) for p in rel]
    probs = {m: predict(os.path.join(args.weights_dir, m), inputs) for m in (BASELINE, PRUNED)}
    thresholds = {m: optimal_thresholds(y, p) for m, p in probs.items()}

    with open(args.thresholds, encoding="utf-8") as f:
        stored = json.load(f)["thresholds"]
    if [stored[c] for c in CHEXPERT_14_CLASSES] != thresholds[PRUNED].tolist():
        raise ValueError("structured_60 eşikleri thresholds.json ile aynı çıkmadı.")

    with open(args.llm_responses, encoding="utf-8") as f:
        served = {r["image"]: r["result"]["predictions"] for r in map(json.loads, f)}
    llm_mask = np.array([p in served for p in rel])
    pred = {m: probs[m] >= thresholds[m] for m in probs}
    # Yerel tahminler, DGX Spark'ta LLM'e gönderilen bulgularla aynı olmalı
    for i in np.flatnonzero(llm_mask):
        if [served[rel[i]][c]["detected"] for c in CHEXPERT_14_CLASSES] != pred[PRUNED][i].tolist():
            raise ValueError(f"Yerel tahmin v3 kaydından farklı: {rel[i]}")

    rows = []
    for scope, mask in (("all", np.ones(len(rel), bool)), ("llm30", llm_mask)):
        for m in (BASELINE, PRUNED):
            for i, c in enumerate(CHEXPERT_14_CLASSES):
                t, p = y[mask, i] == 1, pred[m][mask, i]
                rows.append({"scope": scope, "model": m, "class": c, "images": int(mask.sum()), "threshold": thresholds[m][i],
                             "tp": int((t & p).sum()), "fp": int((~t & p).sum()),
                             "fn": int((t & ~p).sum()), "tn": int((~t & ~p).sum())})
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for scope in ("all", "llm30"):
        for m in (BASELINE, PRUNED):
            s = [r for r in rows if r["scope"] == scope and r["model"] == m and r["class"] != "No Finding"]
            tp, fp, fn = (sum(r[k] for r in s) for k in ("tp", "fp", "fn"))
            print(f"{scope:6} {m:28} TP={tp} FP={fp} FN={fn} duyarlılık=%{100 * tp / (tp + fn):.1f} kesinlik=%{100 * tp / (tp + fp):.1f}")
    print(f"Sonuçlar: {args.output}")


if __name__ == "__main__":
    main()
