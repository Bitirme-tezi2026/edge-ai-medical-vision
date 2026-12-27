"""Build docs/index.html from docs/template.html + results/ (exact values, no manual transcription).

Usage (repo root):  python docs/build.py   then   python docs/verify.py
"""
import csv, glob, json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(HERE)
TPL = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "template.html")
RES = os.path.join(ROOT, "results")


def num(v):
    if v == "":
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        f = float(v)
        return int(f) if v.isdigit() else f
    except ValueError:
        return v


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return [{k: num(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def device_of(tag):
    for prefix, dev in (("dgxspark", "dgxspark"), ("local_rtx3080", "rtx3080"), ("rtx3080", "rtx3080"),
                        ("rpi4", "rpi4"), ("desktop_cpu", "desktop_cpu")):
        if tag.startswith(prefix):
            return dev
    raise ValueError(tag)


data = {}
data["accuracy"] = read(os.path.join(RES, "accuracy_summary.csv"))
pc = read(os.path.join(RES, "per_class_auroc.csv"))
with open(os.path.join(RES, "per_class_auroc.csv"), encoding="utf-8") as fh:
    data["classes"] = fh.readline().strip().split(",")[1:]
data["per_class"] = {r["model"]: {c: r[c] for c in data["classes"]} for r in pc}
data["offline"] = {d: read(os.path.join(RES, f"offline_benchmark_{d}.csv")) for d in ("rpi4", "desktop_cpu", "rtx3080", "dgxspark")}

order_dev = ["rpi4", "desktop_cpu", "rtx3080", "dgxspark"]
order_model = ["baseline_densenet121.onnx", "structured_20.onnx", "structured_40.onnx", "structured_60.onnx"]
p2 = []
for f in glob.glob(os.path.join(RES, "phase2_summary_*.csv")):
    for r in read(f):
        r["device"] = device_of(r["tag"]); r["source"] = os.path.basename(f)
        # Per-image details: median/max of io_preprocess, to expose outliers hidden by the mean.
        det = read(f.replace("phase2_summary_", "phase2_details_"))
        io = sorted(x["io_preprocess_ms"] for x in det)
        n_io = len(io)
        r["details_n"] = n_io
        r["details_io_p50_ms"] = round(io[n_io // 2] if n_io % 2 else (io[n_io // 2 - 1] + io[n_io // 2]) / 2, 2)
        r["details_io_max_ms"] = io[-1]
        r["details_io_gt15_count"] = sum(1 for x in io if x > 15)
        p2.append(r)
p2.sort(key=lambda r: (order_dev.index(r["device"]), order_model.index(r["model"])))
data["phase2"] = p2

def scenario_of(r):
    """v2 senaryo anahtarı: plain / gradcam_text / gradcam_image / llm."""
    if r["generate_report"]:
        return "llm"
    if r["include_gradcam"]:
        return "gradcam_" + (r["gradcam_format"] or "image")
    return "plain"


# Faz 3: v2 dosyaları (v1 satırları Grad-CAM/LLM süresini ağ süresine sayıyordu, karşılaştırılamaz).
# LLM senaryosu v3'ten alınır: v2 LLM ölçümünde rapor metinleri boştu (2500 token sınırı).
LLM_V3 = "dgxspark_e2e_v3_llm_text_structured60"
p3 = []
for f in sorted(glob.glob(os.path.join(RES, "e2e_summary_*_v2_*.csv"))) + [os.path.join(RES, f"e2e_summary_{LLM_V3}.csv")]:
    if "_v2_llm_" in os.path.basename(f):
        continue
    for r in read(f):
        r["device"] = device_of(r["tag"]); r["source"] = os.path.basename(f); r["scenario"] = scenario_of(r)
        p3.append(r)
data["phase3"] = p3

# İstatistiksel değerlendirme (scripts/statistical_eval.py çıktısı)
data["stats"] = {
    "summary": read(os.path.join(RES, "stats", "stats_summary.csv")),
    "per_class": [r for r in read(os.path.join(RES, "stats", "per_class.csv")) if r["model"] == "structured_60.onnx"],
}

# Bağımsız test kümesi (scripts/external_test_eval.py çıktıları)
EXT = os.path.join(RES, "external_test")
data["external"] = {
    "parity": read(os.path.join(EXT, "parity.csv")),
    "summary": read(os.path.join(EXT, "stats_summary.csv")),
    "per_class": read(os.path.join(EXT, "per_class.csv")),
    "thresholds": read(os.path.join(EXT, "fixed_thresholds.csv")),
    "cam": read(os.path.join(EXT, "cam_vs_radiologist.csv")),
}


def parse_thermal(path):
    """'[22:07:36] [ETIKET] temp=45.2'C | throttled=0x0' satırlarını ayrıştırır."""
    out = []
    pat = re.compile(r"^\[(?P<time>[^\]]+)\]\s+\[(?P<label>[^\]]*)\]\s+temp=(?P<temp>[\d.]+)'C\s+\|\s+throttled=(?P<thr>\S+)\s*$")
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            m = pat.match(line.strip())
            if not m:
                raise ValueError(f"Ayrıştırılamayan termal kayıt: {line!r}")
            out.append({"time": m["time"], "label": m["label"], "temp_c": float(m["temp"]), "throttled": m["thr"]})
    return out


data["thermal"] = parse_thermal(os.path.join(RES, "rpi4_thermal_log.txt"))

# PyTorch ↔ ONNX sayısal eşdeğerlik (scripts/verify_onnx_parity.py)
data["parity"] = read(os.path.join(RES, "onnx_parity.csv"))


def _median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def cam_summary(path):
    """scripts/eval_cam_agreement.py görüntü bazlı CSV'sinden özet (NaN değerler hariç, script ile aynı)."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    iou = [float(r["iou"]) for r in rows if r["iou"] not in ("", "nan")]
    rho = [float(r["spearman"]) for r in rows if r["spearman"] not in ("", "nan")]
    hist = [0] * 10
    for x in iou:
        hist[min(9, int(x * 10))] += 1
    return {
        "source": os.path.basename(path), "n": len(rows), "n_iou": len(iou), "n_spearman": len(rho),
        "iou_mean": round(sum(iou) / len(iou), 4), "iou_median": round(_median(iou), 4),
        "spearman_mean": round(sum(rho) / len(rho), 4), "spearman_median": round(_median(rho), 4),
        "zone_match_pct": round(100 * sum(r["zone_match"] == "True" for r in rows) / len(rows), 1),
        "top_class_match_pct": round(100 * sum(r["top_class_match"] == "True" for r in rows) / len(rows), 1),
        "iou_hist": hist,
    }


data["cam_agreement"] = cam_summary(os.path.join(RES, "cam_agreement_structured60.csv"))

with open(os.path.join(RES, "thresholds.json"), encoding="utf-8") as fh:
    data["thresholds"] = json.load(fh)

# LLM raporları (v3): üç örnek vaka ve rapor denetimi özeti
CASE_PATIENTS = ("patient64541", "patient64542", "patient64543")
with open(os.path.join(RES, "dgxspark_llm_responses_v3.jsonl"), encoding="utf-8") as fh:
    llm_rows = [json.loads(line) for line in fh if line.strip()]
data["cases"] = [r for r in llm_rows if r["image"].endswith("view1_frontal.jpg") and r["image"].split("/")[1] in CASE_PATIENTS]
assert len(data["cases"]) == len(CASE_PATIENTS)


def llm_summary():
    """v3 LLM ölçümünün süre dağılımı, kural denetimi ve Grad-CAM/bulgu uyumu."""
    with open(os.path.join(RES, f"e2e_details_{LLM_V3}.csv"), newline="", encoding="utf-8") as fh:
        det = [r for r in csv.DictReader(fh) if r["llm_status"] == "ok"]
    with open(os.path.join(RES, "llm_report_validation_dgxspark_v3.csv"), newline="", encoding="utf-8") as fh:
        val = list(csv.DictReader(fh))
    ms = [float(r["llm_ms"]) for r in det]
    found = [r["result"] for r in llm_rows if r["result"]["detected_findings"]]
    return {
        "n": len(llm_rows), "filled": sum(int(r["llm_chars"]) > 0 for r in det),
        "p50_ms": round(_median(ms), 2), "min_ms": min(ms), "max_ms": max(ms),
        "passed": sum(r["pass"] == "True" for r in val), "certainty_warnings": sum(bool(r["warnings"]) for r in val),
        "with_findings": len(found),
        "cam_class_mismatch": sum(r["focus_disease_gradcam"] not in [d["class"] for d in r["detected_findings"]] for r in found),
        "with_findings_and_zone": sum(r["view"] == "frontal" for r in found),
    }


data["llm"] = llm_summary()

# Bulgu düzeyinde hata sayıları (scripts/error_analysis.py): "No Finding" bir bulgu sayılmaz
err = {}
for r in read(os.path.join(RES, "error_analysis.csv")):
    if r["class"] == "No Finding":
        continue
    e = err.setdefault(r["scope"], {}).setdefault(r["model"], {"images": r["images"], "tp": 0, "fp": 0, "fn": 0, "fn_ecm": 0})
    for k in ("tp", "fp", "fn"):
        e[k] += r[k]
    if r["class"] == "Enlarged Cardiomediastinum":
        e["fn_ecm"] = r["fn"]
data["errors"] = err


def bridge_summary():
    """Metin köprüsü deneyi: grup başına hatalı rapor sayısı ve eşleştirilmiş kesin McNemar p değerleri."""
    folder = os.path.join(RES, "llm_bridge_sayim")
    with open(os.path.join(folder, "ANAHTAR_sayim_bitmeden_acma.json"), encoding="utf-8") as fh:
        key = json.load(fh)["anahtar"]

    def mcnemar(b, c):
        return min(1.0, 2 * sum(math.comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c))

    out = {}
    for rater, name in (("agreed", "ortak_kararlar"), ("researcher", "sayim_sonucu"), ("assistant", "claude_isaretleri_sayim_bitmeden_acma")):
        with open(os.path.join(folder, name + ".csv"), newline="", encoding="utf-8-sig") as fh:
            marks = {r["kod"]: r for r in csv.DictReader(fh, delimiter=";")}
        for part, old in (("main", False), ("main_old64562", True), ("extra", False)):
            codes = {g: {k["image"]: k["kod"] for k in key if k["bolum"] == (2 if part == "extra" else 1) and k["grup"] == g} for g in "ABC"}
            if old:
                codes["A"].update({k["image"]: k["kod"] for k in key if k["grup"] == "A_eski"})
            res = {"n": {g: len(codes[g]) for g in "ABC"}}
            for q in ("H1", "H2", "H3", "H4"):
                hit = {g: {img: marks[c][q] == "1" for img, c in codes[g].items()} for g in "ABC"}
                res[q] = {g: sum(hit[g].values()) for g in "ABC"}
                for x, y in ("AC", "AB", "BC"):
                    both = [i for i in hit[x] if i in hit[y]]
                    res[q]["p_" + x + y] = round(mcnemar(sum(hit[x][i] and not hit[y][i] for i in both), sum(hit[y][i] and not hit[x][i] for i in both)), 4)
            out.setdefault(rater, {})[part] = res
    return out


data["bridge"] = bridge_summary()

blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
with open(TPL, encoding="utf-8") as fh:
    html = fh.read()
assert html.count("__DATA__") == 1
os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
with open(os.path.join(ROOT, "docs", "index.html"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write(html.replace("__DATA__", blob))
print("phase2 rows", len(p2), "phase3 rows", len(p3), "bytes", len(html) + len(blob))
