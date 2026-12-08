"""Independently re-read results/ and compare to the DATA block embedded in docs/index.html."""
import csv, glob, json, os, re, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
html = open(os.path.join(ROOT, "docs", "index.html"), encoding="utf-8").read()
blob = re.search(r"/\*DATA-BEGIN\*/(.*)/\*DATA-END\*/", html, re.S).group(1).replace("<\\/", "</")
D = json.loads(blob)
bad = 0
checked = 0


def cmp(label, a, b):
    global bad, checked
    checked += 1
    if b == "":
        ok = a is None
    elif b in ("True", "False"):
        ok = a == (b == "True")
    else:
        try:
            ok = abs(float(a) - float(b)) < 1e-12
        except (TypeError, ValueError):
            ok = str(a) == b
    if not ok:
        bad += 1
        print("MISMATCH", label, a, b)


def rows(p):
    return list(csv.DictReader(open(p, newline="", encoding="utf-8")))


for r in rows(os.path.join(RES, "accuracy_summary.csv")):
    e = next(x for x in D["accuracy"] if x["model"] == r["model"])
    for k, v in r.items():
        cmp(f"acc {r['model']} {k}", e[k], v)
for r in rows(os.path.join(RES, "per_class_auroc.csv")):
    for k, v in r.items():
        if k != "model":
            cmp(f"pc {r['model']} {k}", D["per_class"][r["model"]][k], v)
for d in ("rpi4", "desktop_cpu", "rtx3080", "dgxspark"):
    for r in rows(os.path.join(RES, f"offline_benchmark_{d}.csv")):
        e = next(x for x in D["offline"][d] if x["model"] == r["model"])
        for k, v in r.items():
            cmp(f"off {d} {r['model']} {k}", e[k], v)
for kind, key in (("phase2_summary_*.csv", "phase2"), ("e2e_summary_*.csv", "phase3")):
    files = glob.glob(os.path.join(RES, kind))
    assert len(files) == len(D[key]), (key, len(files), len(D[key]))
    for f in files:
        for r in rows(f):
            e = next(x for x in D[key] if x["tag"] == r["tag"])
            for k, v in r.items():
                cmp(f"{key} {r['tag']} {k}", e[k], v)
# derived per-image statistics (phase2 details)
import statistics
for r2 in D["phase2"]:
    det = rows(os.path.join(RES, r2["source"].replace("phase2_summary_", "phase2_details_")))
    io = [float(x["io_preprocess_ms"]) for x in det]
    cmp(f"p2det {r2['tag']} n", r2["details_n"], str(len(io)))
    cmp(f"p2det {r2['tag']} p50", r2["details_io_p50_ms"], str(round(statistics.median(io), 2)))
    cmp(f"p2det {r2['tag']} max", r2["details_io_max_ms"], str(max(io)))
    cmp(f"p2det {r2['tag']} gt15", r2["details_io_gt15_count"], str(sum(1 for x in io if x > 15)))
assert D["thresholds"] == json.load(open(os.path.join(RES, "thresholds.json"), encoding="utf-8"))
assert D["cases"] == json.load(open(os.path.join(RES, "dgxspark_sample_clinical_reports.json"), encoding="utf-8"))
# headline numbers quoted in hard-coded prose
acc = {x["model"]: x for x in D["accuracy"]}
print("size reduction %.1f%%" % ((1 - acc["structured_60.onnx"]["size_mb"] / acc["baseline_densenet121.onnx"]["size_mb"]) * 100))
for i, pct in ((0, "39.18"), (1, "70.32"), (1, "15.19"), (2, "60.89")):
    assert pct in json.dumps(D["cases"][i]), pct
print(f"checked {checked} CSV values, {bad} mismatches; thresholds.json + clinical JSON identical")
sys.exit(1 if bad else 0)
