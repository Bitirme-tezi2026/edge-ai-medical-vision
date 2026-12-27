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
for kind, key in (("phase2_summary_*.csv", "phase2"), ("e2e_summary_*_v2_*.csv", "phase3")):
    files = glob.glob(os.path.join(RES, kind))
    if key == "phase3":  # geçersiz v2 LLM ölçümü yerine v3 kullanılır
        files = [f for f in files if "_v2_llm_" not in f] + [os.path.join(RES, "e2e_summary_dgxspark_e2e_v3_llm_text_structured60.csv")]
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
# phase3 senaryo anahtarı
for r3 in D["phase3"]:
    exp = "llm" if r3["generate_report"] else ("gradcam_" + (r3["gradcam_format"] or "image") if r3["include_gradcam"] else "plain")
    cmp(f"phase3 {r3['tag']} scenario", r3["scenario"], exp)
# istatistik CSV'leri
for r in rows(os.path.join(RES, "stats", "stats_summary.csv")):
    e = next(x for x in D["stats"]["summary"] if x["model"] == r["model"])
    for k, v in r.items():
        cmp(f"stats {r['model']} {k}", e[k], v)
s60_pc = [r for r in rows(os.path.join(RES, "stats", "per_class.csv")) if r["model"] == "structured_60.onnx"]
assert len(s60_pc) == len(D["stats"]["per_class"]), "stats per_class satır sayısı"
for r in s60_pc:
    e = next(x for x in D["stats"]["per_class"] if x["class"] == r["class"])
    for k, v in r.items():
        cmp(f"stats_pc {r['class']} {k}", e[k], v)
# bağımsız test kümesi (scripts/external_test_eval.py)
for part, fname in (("parity", "parity"), ("summary", "stats_summary"), ("per_class", "per_class"),
                    ("thresholds", "fixed_thresholds"), ("cam", "cam_vs_radiologist")):
    ext = rows(os.path.join(RES, "external_test", f"{fname}.csv"))
    assert len(ext) == len(D["external"][part]), f"external {part} satır sayısı"
    for i, (r, e) in enumerate(zip(ext, D["external"][part])):
        assert set(r) == set(e), f"external {part} sütunları"
        for k, v in r.items():
            cmp(f"external {part} {i} {k}", e[k], v)
# termal log (ham satırlarla bire bir)
th_lines = [ln.strip() for ln in open(os.path.join(RES, "rpi4_thermal_log.txt"), encoding="utf-8") if ln.strip()]
assert len(th_lines) == len(D["thermal"]), ("thermal", len(th_lines), len(D["thermal"]))
for ln, t in zip(th_lines, D["thermal"]):
    checked += 1
    if ln != f"[{t['time']}] [{t['label']}] temp={t['temp_c']}'C | throttled={t['throttled']}":
        bad += 1
        print("MISMATCH thermal", ln, t)
# ONNX parity (scripts/verify_onnx_parity.py)
par = rows(os.path.join(RES, "onnx_parity.csv"))
assert len(par) == len(D["parity"]), "parity satır sayısı"
for r in par:
    e = next(x for x in D["parity"] if x["model"] == r["model"])
    for k, v in r.items():
        cmp(f"parity {r['model']} {k}", e[k], v)
# Grad-CAM uyumu (scripts/eval_cam_agreement.py): özet bağımsız olarak yeniden hesaplanır
cam = rows(os.path.join(RES, "cam_agreement_structured60.csv"))
import math
iou = [float(r["iou"]) for r in cam if r["iou"] and not math.isnan(float(r["iou"]))]
rho = [float(r["spearman"]) for r in cam if r["spearman"] and not math.isnan(float(r["spearman"]))]
C = D["cam_agreement"]
for k, val in (("n", len(cam)), ("n_iou", len(iou)), ("n_spearman", len(rho)),
               ("iou_mean", round(statistics.fmean(iou), 4)), ("iou_median", round(statistics.median(iou), 4)),
               ("spearman_mean", round(statistics.fmean(rho), 4)), ("spearman_median", round(statistics.median(rho), 4)),
               ("zone_match_pct", round(100 * sum(r["zone_match"] == "True" for r in cam) / len(cam), 1)),
               ("top_class_match_pct", round(100 * sum(r["top_class_match"] == "True" for r in cam) / len(cam), 1))):
    cmp(f"cam {k}", C[k], str(val))
cmp("cam hist total", sum(C["iou_hist"]), str(len(iou)))
assert D["thresholds"] == json.load(open(os.path.join(RES, "thresholds.json"), encoding="utf-8"))
# LLM raporları (v3): vakalar ham kayıtla birebir, özet bağımsız olarak yeniden hesaplanır
L3 = {r["image"]: r["result"] for r in map(json.loads, open(os.path.join(RES, "dgxspark_llm_responses_v3.jsonl"), encoding="utf-8"))}
assert [c["image"] for c in D["cases"]] == [f"valid/patient{p}/study1/view1_frontal.jpg" for p in (64541, 64542, 64543)]
assert all(c["result"] == L3[c["image"]] for c in D["cases"])
ldet = rows(os.path.join(RES, "e2e_details_dgxspark_e2e_v3_llm_text_structured60.csv"))
lval = rows(os.path.join(RES, "llm_report_validation_dgxspark_v3.csv"))
assert [r["image_path"] for r in ldet] == list(L3) == [r["id"] for r in lval]
lms = [float(r["llm_ms"]) for r in ldet]
pos = [r for r in L3.values() if any(p["detected"] for c, p in r["predictions"].items() if c != "No Finding")]
for k, val in (("n", len(L3)), ("filled", sum(bool(r["clinical_report"]["summary"].strip()) for r in L3.values())),
               ("p50_ms", round(statistics.median(lms), 2)), ("min_ms", min(lms)), ("max_ms", max(lms)),
               ("passed", sum(r["pass"] == "True" for r in lval)),
               ("certainty_warnings", sum("tespit edilmiştir" in r["clinical_report"]["summary"] for r in L3.values())),
               ("with_findings", len(pos)),
               ("cam_class_mismatch", sum(not r["predictions"][r["focus_disease_gradcam"]]["detected"] for r in pos)),
               ("with_findings_and_zone", sum(not r["gradcam_region"].startswith("lateral") for r in pos))):
    cmp(f"llm {k}", D["llm"][k], str(val))
# Grad-CAM sınıf seçimi düzeltmesinden sonra yeniden üretilen iki rapor: tahminler aynı, CAM sınıfı eşik üstü bulgu
fix = [json.loads(line) for line in open(os.path.join(RES, "dgxspark_llm_responses_v3_camfix.jsonl"), encoding="utf-8")]
assert {r["image"] for r in fix} == {i for i, r in L3.items() if r in pos and not r["predictions"][r["focus_disease_gradcam"]]["detected"]}
assert all(r["result"]["predictions"] == L3[r["image"]]["predictions"]
           and r["result"]["predictions"][r["result"]["focus_disease_gradcam"]]["detected"] for r in fix)
# Hata analizi: toplamlar CSV'den, 30 görüntünün model tarafı ayrıca ham v3 kayıtlarından yeniden sayılır
ea = rows(os.path.join(RES, "error_analysis.csv"))
assert len(ea) == 2 * 2 * 14
for scope, models in D["errors"].items():
    for m, e in models.items():
        sub = [r for r in ea if r["scope"] == scope and r["model"] == m and r["class"] != "No Finding"]
        for k in ("tp", "fp", "fn"):
            cmp(f"err {scope} {m} {k}", e[k], str(sum(int(r[k]) for r in sub)))
        cmp(f"err {scope} {m} ecm", e["fn_ecm"], next(r["fn"] for r in sub if r["class"] == "Enlarged Cardiomediastinum"))
        cmp(f"err {scope} {m} n", e["images"], str({"all": 234, "llm30": len(L3)}[scope]))
for r in ea:
    assert sum(int(r[k]) for k in ("tp", "fp", "fn", "tn")) == int(r["images"]), r
    if r["scope"] == "llm30" and r["model"] == "structured_60.onnx":
        cmp(f"err llm30 detected {r['class']}", sum(x["predictions"][r["class"]]["detected"] for x in L3.values()), str(int(r["tp"]) + int(r["fp"])))
# Metin köprüsü deneyi: sayılar anahtar ve sayım dosyalarından bağımsız olarak yeniden hesaplanır
BR = os.path.join(RES, "llm_bridge_sayim")
bkey = json.load(open(os.path.join(BR, "ANAHTAR_sayim_bitmeden_acma.json"), encoding="utf-8"))["anahtar"]
marks = {n: {r["kod"]: r for r in csv.DictReader(open(os.path.join(BR, f), newline="", encoding="utf-8-sig"), delimiter=";")}
         for n, f in (("agreed", "ortak_kararlar.csv"), ("researcher", "sayim_sonucu.csv"), ("assistant", "claude_isaretleri_sayim_bitmeden_acma.csv"))}
form = json.loads(re.search(r'const D=(\[.*?\]),FID=', open(os.path.join(BR, "sayim_formu.html"), encoding="utf-8").read(), re.S).group(1))
gen = {(r["image"], r["group"]): r["summary"].strip() for r in map(json.loads, open(os.path.join(RES, "llm_bridge_reports_bc.jsonl"), encoding="utf-8")) if r["status"] == "ok"}
gen.update({(i, "A"): r["clinical_report"]["summary"].strip() for i, r in L3.items()})
gen[("valid/patient64562/study1/view1_frontal.jpg", "A_eski")] = gen[("valid/patient64562/study1/view1_frontal.jpg", "A")]
gen.update({(r["image"], "A"): r["result"]["clinical_report"]["summary"].strip() for r in fix})
assert all(gen[(k["image"], k["grup"])] == f["text"] and k["kod"] == f["code"] for k, f in zip(bkey, form)) and len(bkey) == len(form) == 69
for k in bkey:
    for q in ("H1", "H2", "H3", "H4"):
        a, b, c = (marks[n][k["kod"]][q] for n in ("agreed", "researcher", "assistant"))
        assert {a, b, c} <= {"0", "1"} and a in (b, c), (k, q)
for n, parts in D["bridge"].items():
    for part, e in parts.items():
        drop = "A" if part == "main_old64562" else "A_eski"
        sel = {}
        for k in bkey:
            if k["bolum"] == (2 if part == "extra" else 1) and not ("64562" in k["image"] and k["grup"] == drop):
                sel[(k["grup"][0], k["image"])] = marks[n][k["kod"]]
        for g in "ABC":
            cmp(f"bridge {n} {part} n {g}", e["n"][g], str(sum(x[0] == g for x in sel)))
            for q in ("H1", "H2", "H3", "H4"):
                cmp(f"bridge {n} {part} {q} {g}", e[q][g], str(sum(int(v[q]) for x, v in sel.items() if x[0] == g)))
        for q in ("H1", "H2", "H3", "H4"):
            for x, y in ("AC", "AB", "BC"):
                d = [int(v[q]) - int(sel[(y, i)][q]) for (g, i), v in sel.items() if g == x and (y, i) in sel]
                lo, m = min(d.count(1), d.count(-1)), d.count(1) + d.count(-1)
                cmp(f"bridge {n} {part} {q} p{x}{y}", e[q]["p_" + x + y], str(round(min(1.0, sum(math.comb(m, j) for j in range(lo + 1)) * 2.0 ** (1 - m)), 4)))
# headline numbers quoted in hard-coded prose
acc = {x["model"]: x for x in D["accuracy"]}
print("size reduction %.1f%%" % ((1 - acc["structured_60.onnx"]["size_mb"] / acc["baseline_densenet121.onnx"]["size_mb"]) * 100))
for i, pct in ((0, "39.18"), (1, "70.32"), (1, "15.19"), (2, "60.89")):
    assert pct in json.dumps(D["cases"][i]), pct
print(f"checked {checked} CSV values, {bad} mismatches; thresholds.json + clinical reports identical")
sys.exit(1 if bad else 0)
