"""Build docs/index.html from docs/template.html + results/ (exact values, no manual transcription).

Usage (repo root):  python docs/build.py   then   python docs/verify.py
"""
import csv, glob, json, os, sys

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

p3 = []
for f in glob.glob(os.path.join(RES, "e2e_summary_*.csv")):
    for r in read(f):
        r["device"] = device_of(r["tag"]); r["source"] = os.path.basename(f); p3.append(r)
data["phase3"] = p3

with open(os.path.join(RES, "thresholds.json"), encoding="utf-8") as fh:
    data["thresholds"] = json.load(fh)
with open(os.path.join(RES, "dgxspark_sample_clinical_reports.json"), encoding="utf-8") as fh:
    data["cases"] = json.load(fh)

blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
with open(TPL, encoding="utf-8") as fh:
    html = fh.read()
assert html.count("__DATA__") == 1
os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
with open(os.path.join(ROOT, "docs", "index.html"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write(html.replace("__DATA__", blob))
print("phase2 rows", len(p2), "phase3 rows", len(p3), "bytes", len(html) + len(blob))
