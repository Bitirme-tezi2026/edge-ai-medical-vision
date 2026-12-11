"""PyTorch ↔ ONNX sayısal eşdeğerlik kontrolü (dışa aktarılmış mevcut modeller için; yeniden eğitim yok).

Her weights/*.onnx için eşleşen PyTorch ağırlığı yüklenir:
  baseline_densenet121.onnx -> checkpoints/best_densenet121.pth (state_dict)
  unstructured_N.onnx       -> weights/unstructured_N.pth (state_dict)
  structured_N.onnx         -> weights/structured_N_full.pth (bütün model; torch_pruning gerekir)
ve aynı N doğrulama görüntüsünde (CPU, fp32) max |Δlogit| ile max |Δprob| raporlanır.

Kullanım:
  python scripts/verify_onnx_parity.py --data-root <veri_kökü> [--num-images 50] [--output parity.csv]
"""
import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.paths import resolve_data_root  # noqa: E402


def matching_pth(onnx_path: str, weights_dir: str, baseline_ckpt: str) -> str:
    stem = os.path.splitext(os.path.basename(onnx_path))[0]
    if stem.startswith("structured_"):
        return os.path.join(weights_dir, f"{stem}_full.pth")
    if stem.startswith("unstructured_"):
        return os.path.join(weights_dir, f"{stem}.pth")
    return baseline_ckpt


def main():
    parser = argparse.ArgumentParser(description="PyTorch vs ONNX Runtime çıktı eşdeğerliği")
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--baseline-ckpt", default=os.path.join("checkpoints", "best_densenet121.pth"))
    parser.add_argument("--data-root", default="", help="Veri kökü (varsayılan: $CHEXPERT_DATA_ROOT veya ./data)")
    parser.add_argument("--num-images", type=int, default=50)
    parser.add_argument("--atol-logit", type=float, default=1e-3)
    parser.add_argument("--atol-prob", type=float, default=1e-4)
    parser.add_argument("--models", nargs="*", default=None, help="Yalnızca bu .onnx dosya adları")
    parser.add_argument("--output", default="", help="Sonuç CSV yolu (isteğe bağlı)")
    args = parser.parse_args()

    import onnxruntime as ort
    import torch
    from torch.utils.data import DataLoader, Subset
    from torchvision import transforms

    from src.cam_utils import load_cam_model
    from src.dataset import CheXpertDataset

    data_root = resolve_data_root(args.data_root)
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = CheXpertDataset(os.path.join(data_root, "valid.csv"), data_root, transform=tf)
    ds = Subset(ds, range(min(args.num_images, len(ds))))
    images = torch.cat([x for x, _ in DataLoader(ds, batch_size=1, shuffle=False)], dim=0)
    print(f"{len(images)} doğrulama görüntüsü, CPU fp32 karşılaştırması")

    onnx_files = sorted(glob.glob(os.path.join(args.weights_dir, "*.onnx")))
    if args.models:
        onnx_files = [p for p in onnx_files if os.path.basename(p) in args.models]

    device = torch.device("cpu")
    rows, failures = [], 0
    for onnx_path in onnx_files:
        name = os.path.basename(onnx_path)
        pth = matching_pth(onnx_path, args.weights_dir, args.baseline_ckpt)
        row = {"model": name, "pytorch_checkpoint": os.path.basename(pth), "num_images": len(images)}
        if not os.path.exists(pth):
            row.update({"status": "atlandı (pth yok)"})
            rows.append(row)
            print(f"  {name:<28} atlandı: {pth} yok")
            continue
        try:
            model = load_cam_model(pth, device)
        except Exception as exc:
            row.update({"status": f"atlandı ({type(exc).__name__})"})
            rows.append(row)
            print(f"  {name:<28} atlandı: {exc}")
            continue

        with torch.no_grad():
            pt_logits = model(images).numpy()
        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        ox_logits = np.vstack([session.run(None, {input_name: images[i:i + 1].numpy()})[0] for i in range(len(images))])

        d_logit = np.abs(pt_logits - ox_logits)
        sig = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731
        d_prob = np.abs(sig(pt_logits) - sig(ox_logits))
        ok = bool(d_logit.max() <= args.atol_logit and d_prob.max() <= args.atol_prob)
        failures += 0 if ok else 1
        row.update({
            "max_abs_logit_diff": float(f"{d_logit.max():.3e}"),
            "mean_abs_logit_diff": float(f"{d_logit.mean():.3e}"),
            "max_abs_prob_diff": float(f"{d_prob.max():.3e}"),
            "status": "OK" if ok else "FAIL",
        })
        rows.append(row)
        print(f"  {name:<28} max|Δlogit|={d_logit.max():.2e}  max|Δprob|={d_prob.max():.2e}  -> {row['status']}")
        del model, session

    if args.output and rows:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        fields = ["model", "pytorch_checkpoint", "num_images", "max_abs_logit_diff", "mean_abs_logit_diff",
                  "max_abs_prob_diff", "status"]
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Sonuçlar: {args.output}")

    print(f"\nEşik: |Δlogit| <= {args.atol_logit}, |Δprob| <= {args.atol_prob}; başarısız: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
