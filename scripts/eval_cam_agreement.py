"""Baseline ve budanmış model Grad-CAM uyumu ("budama modelin baktığı yeri değiştiriyor mu?").

valid.csv'deki frontal görüntülerde (202 adet) her iki model için aynı hedef sınıfın Grad-CAM haritası
hesaplanır ve şunlar raporlanır:
  - IoU: yüksek aktivasyon maskeleri (CAM >= eşik, 224x224'e büyütülmüş) arasında
  - Spearman: 7x7 ham CAM ızgaraları arasında sıra korelasyonu
  - zone_match: anatomik zon metinleri (src.cam_utils.describe_cam_region) birebir aynı mı
  - top_class_match: iki modelin en olası patoloji sınıfı (No Finding hariç) aynı mı

Kullanım:
  python scripts/eval_cam_agreement.py --data-root <veri_kökü> \
      --pruned-ckpt weights/structured_60_full.pth --output results/cam_agreement_structured60.csv
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.cam_utils import CAM_HIGH_ACTIVATION, attach_gradcam_hook, describe_cam_region, gradcam_map, load_cam_model  # noqa: E402
from src.classes import CHEXPERT_14_CLASSES  # noqa: E402
from src.paths import resolve_data_root  # noqa: E402

PATHOLOGY_IDX = [i for i, c in enumerate(CHEXPERT_14_CLASSES) if c != "No Finding"]


def top_pathology(probs: np.ndarray) -> int:
    return PATHOLOGY_IDX[int(np.argmax(probs[PATHOLOGY_IDX]))]


def strip_coverage(zone_text: str) -> str:
    """Zon metninden sondaki '(yüksek aktivasyon alanı: %x)' kısmını atar; zon karşılaştırması için."""
    return zone_text.rsplit(" (yüksek aktivasyon alanı", 1)[0]


def mask_iou(cam_a: np.ndarray, cam_b: np.ndarray, threshold: float) -> float:
    a = cam_a >= threshold
    b = cam_b >= threshold
    union = np.logical_or(a, b).sum()
    if union == 0:
        return float("nan")
    return float(np.logical_and(a, b).sum() / union)


def main():
    parser = argparse.ArgumentParser(description="Baseline vs budanmış model Grad-CAM uyum analizi")
    parser.add_argument("--baseline-ckpt", default=os.path.join("checkpoints", "best_densenet121.pth"))
    parser.add_argument("--pruned-ckpt", default=os.path.join("weights", "structured_60_full.pth"))
    parser.add_argument("--data-root", default="", help="Veri kökü (varsayılan: $CHEXPERT_DATA_ROOT veya ./data)")
    parser.add_argument("--target", choices=["baseline_top", "pruned_top"], default="baseline_top",
                        help="Grad-CAM hedef sınıfı hangi modelin en olası patolojisi olsun")
    parser.add_argument("--threshold", type=float, default=CAM_HIGH_ACTIVATION, help="Yüksek aktivasyon maskesi eşiği")
    parser.add_argument("--max-images", type=int, default=0, help="0 = tüm frontal görüntüler")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--output", default="", help="Görüntü bazlı sonuç CSV (isteğe bağlı)")
    args = parser.parse_args()

    import torch
    from PIL import Image
    from scipy.stats import spearmanr
    from torchvision import transforms

    device = torch.device("cuda" if args.device in ("auto", "cuda") and torch.cuda.is_available() else "cpu")
    data_root = resolve_data_root(args.data_root)
    df = pd.read_csv(os.path.join(data_root, "valid.csv"))
    df = df[df["Frontal/Lateral"].str.lower() == "frontal"].reset_index(drop=True)
    if args.max_images > 0:
        df = df.head(args.max_images)

    base = load_cam_model(args.baseline_ckpt, device)
    pruned = load_cam_model(args.pruned_ckpt, device)
    base_hook, pruned_hook = attach_gradcam_hook(base), attach_gradcam_hook(pruned)
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    print(f"{len(df)} frontal görüntü | baseline: {os.path.basename(args.baseline_ckpt)} | "
          f"budanmış: {os.path.basename(args.pruned_ckpt)} | cihaz: {device}")

    rows = []
    for _, r in df.iterrows():
        rel = r["Path"].replace("CheXpert-v1.0-small/", "")
        x = tf(Image.open(os.path.join(data_root, rel)).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            p_base = torch.sigmoid(base(x))[0].cpu().numpy()
            p_pruned = torch.sigmoid(pruned(x))[0].cpu().numpy()
        target = top_pathology(p_base) if args.target == "baseline_top" else top_pathology(p_pruned)

        cam_b = gradcam_map(base, base_hook, x, target)
        cam_p = gradcam_map(pruned, pruned_hook, x, target)
        up_b = cv2.resize(cam_b, (224, 224))
        up_p = cv2.resize(cam_p, (224, 224))
        rho = spearmanr(cam_b.ravel(), cam_p.ravel()).statistic if cam_b.std() > 0 and cam_p.std() > 0 else float("nan")
        zone_b = describe_cam_region(up_b, "frontal")
        zone_p = describe_cam_region(up_p, "frontal")
        rows.append({
            "image_path": rel,
            "target_class": CHEXPERT_14_CLASSES[target],
            "iou": round(mask_iou(up_b, up_p, args.threshold), 4),
            "spearman": round(float(rho), 4),
            "zone_match": strip_coverage(zone_b) == strip_coverage(zone_p),
            "top_class_match": top_pathology(p_base) == top_pathology(p_pruned),
            "baseline_zone": zone_b,
            "pruned_zone": zone_p,
        })

    iou = np.array([r["iou"] for r in rows], dtype=float)
    rho = np.array([r["spearman"] for r in rows], dtype=float)
    print("\nÖzet")
    print(f"  IoU (CAM >= {args.threshold}) ortalama / medyan : {np.nanmean(iou):.4f} / {np.nanmedian(iou):.4f}")
    print(f"  Spearman (7x7) ortalama / medyan       : {np.nanmean(rho):.4f} / {np.nanmedian(rho):.4f}")
    print(f"  Zon metni uyumu                        : %{100 * np.mean([r['zone_match'] for r in rows]):.1f}")
    print(f"  En olası patoloji uyumu                : %{100 * np.mean([r['top_class_match'] for r in rows]):.1f}")

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Görüntü bazlı sonuçlar: {args.output}")


if __name__ == "__main__":
    main()
