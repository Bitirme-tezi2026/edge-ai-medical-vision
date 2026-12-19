"""LLM klinik raporlarının otomatik kural denetimi (anti-halüsinasyon).

Girdi: /predict yanıtlarını içeren JSON (liste; her öğe ya yanıtın kendisi ya da {"image":..., "result": yanıt}),
tek bir yanıt nesnesi veya satır başına bir yanıt içeren JSONL.

Her rapor için denetlenen kurallar:
  sentences   : 3-4 cümle
  closing     : son cümle tam olarak src.clinical_prompt.CLOSING_SENTENCE
  format      : Markdown/madde işareti/başlık yok, tek paragraf
  numbers     : rapordaki her sayı LLM'e verilen girdide (olasılık %, eşik, bulgu sayısı N, Grad-CAM kapsamı) var
  classes     : rapor yalnızca verilen bulgu listesindeki (ve Grad-CAM sınıfındaki) patolojilerden söz ediyor
                (Support Devices / No Finding kurallarda geçtiği için listede yoksa yalnızca uyarı)
Ayrıca kesinlik bildiren ifadeler ("tespit edilmiştir", "doğrulamaktadır" vb.) uyarı olarak listelenir; geçmeyi etkilemez.

Kullanım:
  python scripts/validate_llm_reports.py results/dgxspark_sample_clinical_reports.json [--output rapor.csv] [--strict]
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.clinical_prompt import CLOSING_SENTENCE, select_provided_findings  # noqa: E402

# Sınıf adlarının raporda geçebileceği İngilizce/Türkçe biçimler (küçük harf, Türkçe kurallarıyla)
CLASS_PATTERNS = {
    "Enlarged Cardiomediastinum": ["enlarged cardiomediastinum", "kardiyomediast", "kardiomediast"],
    "Cardiomegaly": ["cardiomegaly", "kardiyomegali", "kardiomegali"],
    "Lung Opacity": ["lung opacity", "opasite", "opakite"],
    "Lung Lesion": ["lung lesion", "lezyon"],
    "Edema": ["edema", "ödem"],
    "Consolidation": ["consolidation", "konsolidasyon"],
    "Pneumonia": ["pneumonia", "pnömoni"],
    "Atelectasis": ["atelectasis", "atelektazi"],
    "Pneumothorax": ["pneumothorax", "pnömotoraks"],
    "Pleural Effusion": ["pleural effusion", "efüzyon", "plevral sıvı"],
    "Pleural Other": ["pleural other", "diğer plevral"],
    "Fracture": ["fracture", "kırık", "fraktür"],
    "Support Devices": ["support device", "destek cihaz"],
    "No Finding": ["no finding", "bulgu yok"],
}
WARN_ONLY_CLASSES = {"Support Devices", "No Finding"}
# Kesinlik bildiren ifadeler: yalnızca uyarı üretir, geçme ölçütünü değiştirmez (olumsuz biçimler eşleşmez)
CERTAINTY_RE = re.compile(
    r"tespit edil(?:miştir|mektedir)|sapta(?:nmıştır|nmaktadır)|mevcuttur|doğrula(?:maktadır|mıştır|r\b)|kanıtla(?:maktadır|r\b)"
)

NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
F1_NAME_RE = re.compile(r"\bF1\b")  # istemde geçen "Optimal-F1" metrik adı; içindeki 1 sayısal değer değildir
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9\"“(])")
MARKDOWN_RE = re.compile(r"(^\s*([-*•]|\d+[.)])\s+)|(^\s*#)|(\*\*)|(__)|(`)", re.MULTILINE)


def tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def load_items(path: str) -> list[dict]:
    raw = Path(path).read_text(encoding="utf-8").strip()
    if path.endswith(".jsonl"):
        data = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        data = json.loads(raw)
        if isinstance(data, dict):
            data = [data]
    items = []
    for i, entry in enumerate(data):
        result = entry.get("result", entry) if isinstance(entry, dict) else {}
        items.append({"id": entry.get("image", f"#{i}") if isinstance(entry, dict) else f"#{i}", "result": result})
    return items


def ranked_from_predictions(predictions: dict) -> list[dict]:
    ranked = [{"class": c, **v} for c, v in predictions.items() if c != "No Finding"]
    return sorted(ranked, key=lambda x: x["probability"], reverse=True)


def allowed_numbers(provided: list[dict], region: str) -> list[float]:
    nums = [float(len(provided))]
    for item in provided:
        for key in ("percentage", "threshold"):
            if key in item:
                nums.append(float(item[key]))
        if "probability" in item:
            nums.append(float(item["probability"]))
        if "threshold" in item:
            nums.append(float(item["threshold"]) * 100.0)
    if region:
        nums += [float(n.replace(",", ".")) for n in NUMBER_RE.findall(region)]
    return nums


def number_is_allowed(token: str, allowed: list[float]) -> bool:
    norm = token.replace(",", ".")
    value = float(norm)
    decimals = len(norm.split(".")[1]) if "." in norm else 0
    tol = 0.5 * 10 ** (-decimals) + 1e-9  # yuvarlanmış yazımları kabul et (39.18 -> 39.2 / 39)
    return any(abs(value - a) <= tol for a in allowed)


def check_report(result: dict) -> dict:
    report = result.get("clinical_report") or {}
    summary = (report.get("summary") or "").strip()
    if report.get("status") != "ok" or not summary:
        return {"status": "rapor_yok", "pass": False}

    detected = result.get("detected_findings", [])
    ranked = ranked_from_predictions(result.get("predictions", {}))
    provided, _ = select_provided_findings(detected, ranked)
    region = result.get("gradcam_region") or ""
    allowed_classes = {item["class"] for item in provided}
    if result.get("focus_disease_gradcam") and region:
        allowed_classes.add(result["focus_disease_gradcam"])

    text = re.sub(r"[ \t]+", " ", summary)
    sentences = [s for s in SENTENCE_SPLIT_RE.split(re.sub(r"\s*\n\s*", " ", text).strip()) if s.strip()]
    closing_ok = bool(sentences) and sentences[-1].strip() == CLOSING_SENTENCE
    format_ok = not MARKDOWN_RE.search(summary) and not re.search(r"\n\s*\n", summary)

    allowed = allowed_numbers(provided, region)
    number_text = F1_NAME_RE.sub(" ", summary)
    bad_numbers = sorted({tok for tok in NUMBER_RE.findall(number_text) if not number_is_allowed(tok, allowed)})

    low = tr_lower(summary)
    mentioned = {cls for cls, pats in CLASS_PATTERNS.items() if any(p in low for p in pats)}
    outside = mentioned - allowed_classes
    bad_classes = sorted(outside - WARN_ONLY_CLASSES)
    warn_classes = sorted(outside & WARN_ONLY_CLASSES)
    warnings = [f"listede olmayan sınıf anıldı: {c}" for c in warn_classes]
    warnings += [f"kesinlik ifadesi: {w}" for w in sorted(set(CERTAINTY_RE.findall(low)))]

    checks = {
        "sentences_ok": 3 <= len(sentences) <= 4,
        "closing_ok": closing_ok,
        "format_ok": format_ok,
        "numbers_ok": not bad_numbers,
        "classes_ok": not bad_classes,
    }
    return {
        "status": "denetlendi",
        "sentences": len(sentences),
        **checks,
        "hallucinated_numbers": " ".join(bad_numbers),
        "hallucinated_classes": "; ".join(bad_classes),
        "warnings": "; ".join(warnings),
        "pass": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description="LLM klinik rapor kural denetleyicisi")
    parser.add_argument("inputs", nargs="+", help="/predict yanıtları içeren .json / .jsonl dosyaları")
    parser.add_argument("--output", default="", help="Rapor bazlı sonuç CSV (isteğe bağlı)")
    parser.add_argument("--strict", action="store_true", help="Herhangi bir rapor başarısızsa çıkış kodu 1")
    args = parser.parse_args()
    if args.output and Path(args.output).exists():
        parser.error(f"Çıktı dosyası zaten var, üzerine yazılmaz: {args.output}")

    rows = []
    for path in args.inputs:
        for item in load_items(path):
            rows.append({"source": Path(path).name, "id": item["id"], **check_report(item["result"])})

    checked = [r for r in rows if r["status"] == "denetlendi"]
    print(f"{len(rows)} kayıt, {len(checked)} rapor denetlendi")
    for r in rows:
        if r["status"] != "denetlendi":
            print(f"  [-] {r['id']}: rapor yok / LLM başarısız")
            continue
        flags = " ".join(f"{k[:-3]}={'✓' if r[k] else '✗'}" for k in
                         ("sentences_ok", "closing_ok", "format_ok", "numbers_ok", "classes_ok"))
        extra = []
        if r["hallucinated_numbers"]:
            extra.append(f"sayılar: {r['hallucinated_numbers']}")
        if r["hallucinated_classes"]:
            extra.append(f"sınıflar: {r['hallucinated_classes']}")
        if r["warnings"]:
            extra.append(r["warnings"])
        print(f"  [{'+' if r['pass'] else '!'}] {r['id']} | cümle={r['sentences']} {flags}"
              + (f" | {' | '.join(extra)}" if extra else ""))

    if checked:
        print("\nGeçme oranları")
        for key in ("sentences_ok", "closing_ok", "format_ok", "numbers_ok", "classes_ok", "pass"):
            print(f"  {key:<13}: %{100 * sum(bool(r[key]) for r in checked) / len(checked):.1f}")

    if args.output and rows:
        fields = ["source", "id", "status", "sentences", "sentences_ok", "closing_ok", "format_ok", "numbers_ok",
                  "classes_ok", "hallucinated_numbers", "hallucinated_classes", "warnings", "pass"]
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, restval="")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Sonuçlar: {args.output}")

    if args.strict and any(not r["pass"] for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
