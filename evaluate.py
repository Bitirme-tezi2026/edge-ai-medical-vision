import argparse
import json
import os
import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms

from src.dataset import CHEXPERT_14_CLASSES, CheXpertDataset
from src.model import CheXpertDenseNet121
from src.paths import resolve_data_root  # noqa: F401  (evaluate_all.py buradan import eder)
from src.thresholds import UNCALIBRATED_LABEL

# Bir sınıfın eşiği bu sayıdan az pozitif örnekle kalibre edilemez kabul edilir
MIN_POSITIVES_FOR_CALIBRATION = 2


def predict_onnx(onnx_path: str, val_loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    available = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
    print(f"ONNX Runtime Providers: {providers}")

    session = ort.InferenceSession(onnx_path, providers=providers)
    input_name = session.get_inputs()[0].name

    all_probs = []
    all_targets = []
    for images, targets in val_loader:
        for i in range(images.shape[0]):
            img_np = images[i : i + 1].numpy().astype(np.float32)
            logits = session.run(None, {input_name: img_np})[0]
            probs = 1.0 / (1.0 + np.exp(-logits))
            all_probs.append(probs)
        all_targets.append(targets.numpy())

    return np.vstack(all_probs), np.vstack(all_targets)


def predict_pth(pth_path: str, val_loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch Device: {device}")

    model = CheXpertDenseNet121(num_classes=14, pretrained=False).to(device)
    model.load_state_dict(torch.load(pth_path, map_location=device, weights_only=True))
    model.eval()

    all_probs = []
    all_targets = []
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            probs = torch.sigmoid(outputs)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(targets.numpy())

    return np.vstack(all_probs), np.vstack(all_targets)


def evaluate(model_path: str, data_root: str, output_json: str):
    resolved_root = resolve_data_root(data_root)
    valid_csv = os.path.join(resolved_root, "valid.csv")
    if not os.path.exists(valid_csv):
        raise FileNotFoundError(f"valid.csv bulunamadı: {valid_csv}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_dataset = CheXpertDataset(valid_csv, resolved_root, transform=val_transform)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

    print(f"Model değerlendiriliyor: {model_path}")
    if model_path.endswith(".onnx"):
        all_probs, all_targets = predict_onnx(model_path, val_loader)
    else:
        all_probs, all_targets = predict_pth(model_path, val_loader)

    print("\n" + "=" * 80)
    print(f"{'Hastalık Sınıfı':<28} | {'AUROC':<10} | {'En İyi Eşik':<12} | {'Optimal F1':<10}")
    print("=" * 80)

    auc_list = []
    best_f1_list = []
    optimal_thresholds = {}
    positive_counts = {}
    uncalibrated = []
    thresholds_to_test = np.arange(0.10, 0.90, 0.02)

    for i, class_name in enumerate(CHEXPERT_14_CLASSES):
        y_true = all_targets[:, i]
        y_pred_prob = all_probs[:, i]

        if len(np.unique(y_true)) > 1:
            auc = roc_auc_score(y_true, y_pred_prob)
            auc_list.append(auc)
            auc_str = f"{auc:.4f}"
        else:
            auc_str = "Tanımsız*"

        best_f1 = 0.0
        best_th = 0.50
        for th in thresholds_to_test:
            y_pred_bin = (y_pred_prob >= th).astype(int)
            f1 = f1_score(y_true, y_pred_bin, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_th = float(round(th, 2))

        best_f1_list.append(best_f1)
        optimal_thresholds[class_name] = best_th
        n_pos = int(np.sum(y_true >= 0.5))
        positive_counts[class_name] = n_pos
        # F1 hiçbir eşikte 0'ı aşmadıysa eşik 0.50 varsayılanında kalır: kalibre edilmemiş say
        if best_f1 <= 0.0 or n_pos < MIN_POSITIVES_FOR_CALIBRATION:
            uncalibrated.append(class_name)
        note = f"  [{UNCALIBRATED_LABEL}, pozitif={n_pos}]" if class_name in uncalibrated else ""
        print(f"{class_name:<28} | {auc_str:<10} | {best_th:<12.2f} | {best_f1:<10.4f}{note}")

    mean_auc = float(np.mean(auc_list)) if auc_list else 0.0
    mean_f1 = float(np.mean(best_f1_list))

    print("=" * 80)
    print(f"{'Ortalama (Mean)':<28} | {mean_auc:<10.4f} | {'-':<12} | {mean_f1:<10.4f}")
    print("=" * 80)

    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
    payload = {
        "model": os.path.basename(model_path),
        "mean_auroc": round(mean_auc, 4),
        "mean_opt_f1": round(mean_f1, 4),
        "thresholds": optimal_thresholds,
        "positive_counts": positive_counts,
        "uncalibrated_classes": uncalibrated,
        "calibration_note": (
            "Eşikler ve Optimal F1 aynı doğrulama kümesinde (valid.csv, in-sample) hesaplanmıştır; "
            "Optimal F1 iyimser bir üst sınırdır (oracle F1). "
            f"'{UNCALIBRATED_LABEL}' sınıflarında eşik 0.50 varsayılanıdır."
        ),
    }
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nEşik değerleri kaydedildi: {output_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CheXpert model and export optimal F1 thresholds")
    parser.add_argument("--model-path", default="weights/structured_60.onnx", help="Path to .onnx or .pth model")
    parser.add_argument("--data-root", default="", help="CheXpert dataset directory (default: $CHEXPERT_DATA_ROOT or ./data)")
    parser.add_argument("--output-json", default="results/thresholds.json", help="Output JSON file path")
    args = parser.parse_args()
    evaluate(args.model_path, args.data_root, args.output_json)