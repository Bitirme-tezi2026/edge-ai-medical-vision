"""Optimal-F1 eşik dosyası (results/thresholds.json) okuma yardımcıları (torch import etmez)."""
import json
import os
from typing import Optional

from src.classes import CHEXPERT_14_CLASSES

UNCALIBRATED_LABEL = "kalibre edilmedi"
# results/thresholds.json eski biçimde (metadata'sız) ise kullanılan varsayılan liste:
# valid.csv'de pozitif örnek sayısı < 2 olan sınıflar (Lung Lesion: 1, Pleural Other: 1, Fracture: 0).
# Bu sınıflarda F1 taraması hiçbir eşikte 0'ı aşmaz ve eşik 0.50 varsayılanına düşer.
DEFAULT_UNCALIBRATED_CLASSES = ("Lung Lesion", "Pleural Other", "Fracture")


def load_threshold_config(json_path: str) -> dict:
    """Eşikleri ve metadata'yı döndürür.

    Dönüş: {"loaded", "path", "model", "thresholds" (sınıf sırasıyla), "uncalibrated_classes"}
    """
    if not os.path.exists(json_path):
        return {
            "loaded": False,
            "path": json_path,
            "model": None,
            "thresholds": {c: 0.50 for c in CHEXPERT_14_CLASSES},
            "uncalibrated_classes": list(CHEXPERT_14_CLASSES),
        }
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw = data.get("thresholds", data)
    thresholds = {c: float(raw.get(c, 0.50)) for c in CHEXPERT_14_CLASSES}
    uncalibrated = data.get("uncalibrated_classes")
    if uncalibrated is None:
        uncalibrated = [c for c in DEFAULT_UNCALIBRATED_CLASSES if c in thresholds]
    missing = [c for c in CHEXPERT_14_CLASSES if c not in raw]
    return {
        "loaded": True,
        "path": json_path,
        "model": data.get("model"),
        "thresholds": thresholds,
        "uncalibrated_classes": sorted(set(uncalibrated) | set(missing), key=CHEXPERT_14_CLASSES.index),
    }


def thresholds_match_model(config: dict, served_model_name: str) -> Optional[bool]:
    """Eşik dosyasının kalibre edildiği model ile sunulan model aynı mı? Bilinmiyorsa None."""
    if not config.get("model"):
        return None
    return os.path.basename(str(config["model"])) == os.path.basename(served_model_name)
