# CheXpert-EdgeAI: Pruned DenseNet-121 for Chest X-ray Triage from Edge to Cloud

> **TR özet:** CheXpert üzerinde eğitilmiş 14 sınıflı bir DenseNet-121 modeli yapısal ve yapısal olmayan budama ile
> sıkıştırılır, ONNX'e aktarılır ve RTX 3080, masaüstü CPU, Raspberry Pi 4 ve NVIDIA DGX Spark üzerinde
> doğruluk–gecikme ödünleşimi ölçülür. Model, Grad-CAM tabanlı "uzamsal-metin köprüsü" (spatial-text bridge) ve
> yerel LLM klinik ön değerlendirmesi sunan bir FastAPI servisiyle uçtan uca test edilir. Kod yorumları,
> günlükler ve API mesajları Türkçedir.

This repository is a graduation thesis project. It studies how far a CheXpert DenseNet-121 classifier can be compressed
(structured and unstructured pruning, ONNX Runtime) before diagnostic accuracy degrades, and what that buys in latency,
memory and payload size on four hardware tiers: Raspberry Pi 4 (2 GB), a desktop CPU, an RTX 3080 and a DGX Spark.

**Live results dashboard:** <https://bitirme-tezi2026.github.io/edge-ai-medical-vision/> (built from `results/` by
`docs/build.py`, verified by `docs/verify.py`, deployed by `.github/workflows/pages.yml` on every push to `main`).

- [Results at a glance](#results-at-a-glance)
- [Pipeline](#pipeline)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Data and weights](#data-and-weights)
- [Runbook](#runbook)
- [Methodology notes](#methodology-notes-read-before-citing-numbers)
- [Hardware and software environment](#hardware-and-software-environment)
- [License and citation](#license-and-citation)

---

## Results at a glance

Baseline `baseline_densenet121.onnx` (26.98 MB) vs. structured 60% pruning `structured_60.onnx` (4.40 MB, −83.7%).
All latencies are batch 1, p50, in ms. See the [methodology notes](#methodology-notes-read-before-citing-numbers) before
citing them.

**Independent test set** (`results/external_test/`): the official CheXpert test set, 500 patients and 668 images labelled by
radiologists, none of them in the training or validation data. Questions and rules were fixed before the results were seen.
Models and thresholds were not tuned on it.

| Question | Baseline | structured_60 | Difference [95% CI] | p |
|---|---|---|---|---|
| **CheXpert-5 mean AUROC (primary)** | 0.904 | 0.895 | −0.009 [−0.019, +0.002] | 0.114 (bootstrap) |
| **Pneumothorax AUROC (pre-specified, 10 positives)** | 0.982 | 0.936 | −0.046 [−0.083, −0.015] | 0.0045 (DeLong) |
| Grad-CAM vs. radiologist marks, mean IoU over 10 findings | 0.170 | 0.131 | −0.039 [−0.049, −0.030] | – |
| Grad-CAM peak inside the mark (random point: 9%) | 28% | 23% | −5.1 points [−9.2, −0.5] | – |

- No significant CheXpert-5 difference was found, but this does not prove that nothing was lost. On the validation set the difference
  was +0.004.
- The Pneumothorax drop seen on the validation set (0.916 → 0.717) appears again, smaller. With only 10 positives its size is uncertain.
- Pleural Effusion (−0.014, p = 0.010) and Support Devices (−0.013, p = 0.011) are exploratory and do not survive a Bonferroni
  correction over the 13 other classes.
- Localization is weak in both models and worse after pruning. **Do not use the heatmap as proof of where a finding is.** On frontal
  images alone the peak-hit difference is inconclusive.
- The test set also comes from Stanford, so it says nothing about other hospitals. Only the baseline and structured_60 were tested.

All other accuracy numbers in this README are from the validation set unless stated otherwise.

**Phase 1: offline inference** (`results/offline_benchmark_*.csv`, 234 validation images)

| Metric | RTX 3080 (CUDA) | Desktop CPU | DGX Spark (CUDA) | Raspberry Pi 4 |
|---|---|---|---|---|
| Baseline p50 / FPS | 9.69 / 102.7 | 19.16 / 52.5 | 3.57 / 274.1 | 372.08 / 2.7 |
| structured_60 p50 / FPS | 9.41 / 105.9 | 10.23 / 94.1 | 2.77 / 355.9 | 100.03 / 10.0 |
| Pruning speedup | 1.03× | 1.87× | 1.29× | **3.72×** |
| AUROC (13-class) baseline / s60 | 0.8393 / 0.8100 | 0.8394 / 0.8100 | 0.8393 / 0.8093 | 0.8394 / 0.8100 |
| Peak process RAM baseline / s60 (MB) | 808.6 / 823.8\* | 258.2 / 213.9 | 1028.8 / 1085.1\* | 255.8 / 214.2 |

\* CUDA devices: host RAM is dominated by the CUDA context and cuDNN libraries and does not track model size.
Accuracy: CheXpert-5 AUROC 0.8802 → 0.8846 (Δ +0.0044, bootstrap p = 0.51). The 13-class mean Δ is −0.029
(95% CI −0.054…+0.012, p = 0.25). Per class, Pneumothorax drops significantly (DeLong p = 0.007, only 8 positives).

**Phase 3 v2: FastAPI end to end** (`results/e2e_summary_*_v2_*.csv`, 234 requests per scenario, 202 frontal / 32
lateral, 0 failed requests in all 18 core scenarios)

| Server p50 (ms), baseline → s60 | RTX 3080 | DGX Spark | Raspberry Pi 4 |
|---|---|---|---|
| Standard | 12.53 → 12.71 (0.99×) | 4.87 → 3.88 (1.26×) | 383.97 → 110.59 (**3.47×**) |
| Grad-CAM, text bridge | 75.84 → 79.55 | 27.62 → 27.20 | 2799.56 → 1058.01 (**2.65×**) |
| Grad-CAM, Base64 image | 77.96 → 81.69 | 29.23 → 28.77 | 2800.32 → 1067.49 (**2.62×**) |
| Grad-CAM mean, baseline → matched s60 | 61.98 → 64.54 | 22.26 → 23.03 | 2411.07 → 944.12 (2.54×, text) |
| Response size, image → text (s60) | 60.3 → 2.4 KB | 60.3 → 2.4 KB | 60.3 → 2.4 KB (−96%) |

Grad-CAM for `structured_60` uses the matched PyTorch twin `structured_60_full.pth`. On the Raspberry Pi 4 all 14 thermal log entries show
`throttled=0x0` (max 74.0 °C, `results/rpi4_thermal_log.txt`).

On all three devices the client ran on the same machine as the server (the Raspberry Pi was only controlled over SSH).
`network_overhead_ms` is therefore local HTTP transfer time and says nothing about a real hospital network or Wi-Fi.

**Phase 3 v3: local LLM reports** (`results/e2e_summary_dgxspark_e2e_v3_llm_text_structured60.csv`, `qwen3.5:9b`, 10 warm-up +
30 measured requests, 23 frontal / 7 lateral)

| Metric | Value |
|---|---|
| Non-empty reports | 30 / 30 (0 LLM failures) |
| LLM latency, median (min–max) | 148.5 s (101.5–202.9 s) |
| Client end to end, p50 / p95 | 148.5 / 194.6 s |
| Rule checks passed (`validate_llm_reports.py`) | 30 / 30, with 3 warnings for over-certain wording |

- **Setup.** The LLM is served by a shared Ollama service on the university's cluster of six DGX Spark units. The GPU of the unit
  running the API was idle during report generation, so the LLM most likely ran on another unit. The latency reflects shared use,
  not dedicated hardware.
- **Rule checks cover format and faithfulness to the input, not clinical correctness.** A manual read (not by a physician) found
  errors they miss: 5 of the 14 reports with a finding and a zone text place the finding inside the Grad-CAM region (4 of 14 with the
  regenerated `patient64562` report; counted with the fixed criteria of the experiment below). In
  `patient64562` the region belonged to Support Devices but was attributed to Pneumothorax, because the API then computed Grad-CAM for
  the class with the highest raw probability, not for the finding above its threshold (2 of 17 images with findings).
- **Fixed after this run.** Without `target_disease`, Grad-CAM now targets the most probable finding above its threshold, and falls
  back to the highest raw probability only when there is none. This changes the Grad-CAM class for 4 of the 234 validation images;
  predictions are identical. The committed v2 and v3 results were recorded with the old selection. The two
  affected reports were regenerated on the DGX Spark (`results/dgxspark_llm_responses_v3_camfix.jsonl`): both pass the rule checks,
  and the `patient64562` report no longer places Pneumothorax in the Grad-CAM region. They are not part of the 30-report statistics.
- **The reports inherit the classifier's errors.** The LLM never sees the X-ray. See the error analysis below.
- **Do not cite the older LLM run.** The reports of `dgxspark_e2e_v2_llm_text_structured60` were empty: its 2500-token limit was used up
  by reasoning tokens. The API now uses `LLM_MAX_TOKENS` (default 8000) and reports empty or truncated text as `unavailable`.

**Does the zone text reduce unsupported locations in the reports? No reduction was observed.** Protocol fixed before generation:
[`docs/llm_metin_koprusu_protokolu.md`](docs/llm_metin_koprusu_protokolu.md). Same 14 frontal images with findings, same LLM and settings.
Number of reports that assign a finding to an anatomical place:

| Count | A: zone text | B: no zone text, location guessing forbidden | C: no zone text, no location rule | A vs C, exact McNemar p |
|---|---|---|---|---|
| **Agreed decisions (main result)** | **4 / 14** | **0 / 14** | **0 / 14** | 0.125 |
| Researcher's first count | 7 / 14 | 0 / 14 | 0 / 14 | 0.016 |
| AI assistant's first count | 4 / 14 | 0 / 14 | 0 / 14 | 0.125 |

- Without the zone text the LLM invented no locations, even when nothing forbade it. With it, the LLM sometimes reported the region the
  model looked at as the place of the finding, although the prompt forbids this.
- **Preliminary.** The sample is small, significance depends on the rater, and A and C also differ in the rules tied to the zone text.
- The second rater was an AI assistant (Claude), which also proposed how to settle the 23 differing decisions (of 276). Clinical
  correctness was not assessed.
- One group C report (`patient64547` view1, no findings, not part of the main analysis) hit the 8000-token limit in all three attempts.
- Untested suggestion: show the zone text next to the report instead of giving it to the LLM.

**Where do missed findings and false alarms come from?** (`results/error_analysis.csv`, model findings vs. dataset labels, "No
Finding" excluded, each model at its own in-sample Optimal-F1 thresholds)

| Images | Model | Correct | Missed | False alarms | Sensitivity | Precision |
|---|---|---|---|---|---|---|
| 30 with LLM reports | Baseline | 38 | 23 | 9 | 62.3% | 80.9% |
| 30 with LLM reports | structured_60 | 30 | 31 | 9 | 49.2% | 76.9% |
| All 234 | Baseline | 422 | 231 | 152 | 64.6% | 73.5% |
| All 234 | structured_60 | 408 | 245 | 144 | 62.5% | 73.9% |

- Most errors exist before pruning. Pruning adds 8 missed findings on the 30 images and 14 on all 234.
- Enlarged Cardiomediastinum alone accounts for 103 of the 245 missed findings. Its AUROC is close to
  chance even in the baseline (0.504), so a lower threshold would not make the model better at recognising it.
- The 30 images are the first 30 of `valid.csv`, not a random sample. Do not use them as an accuracy estimate.

## Pipeline

```mermaid
flowchart LR
    A[CheXpert train.csv<br/>U-Ones: Atelectasis, Edema<br/>U-Zeros: others] --> B[train.py<br/>DenseNet-121, AdamW, AMP]
    B --> C[checkpoints/best_densenet121.pth]
    C --> D[src/optimize.py<br/>L1 unstructured 20/40/60%<br/>channel pruning 20/40/60%<br/>+2 epoch fine-tune]
    D --> E[weights/*.onnx<br/>opset 17, dynamic batch]
    E --> F[evaluate.py / evaluate_all.py<br/>AUROC, Optimal-F1 thresholds]
    E --> G[Phase 1: benchmark_onnx.py<br/>pure inference, isolated RSS]
    E --> H[Phase 2: benchmark_phase2.py<br/>local E2E, no HTTP]
    E --> I[Phase 3: api/api.py + benchmark_e2e.py<br/>HTTP, Grad-CAM, LLM]
    I --> J[Grad-CAM zone text<br/>spatial-text bridge]
    J --> K[Local LLM<br/>Turkish clinical paragraph]
    F --> L[scripts/statistical_eval.py<br/>bootstrap CI, DeLong, ECE]
    G & H & I --> M[results/*.csv]
    M --> N[docs/ dashboard<br/>build.py + verify.py]
```

**Spatial-text bridge.** Instead of sending a ~60 KB Base64 heatmap, the edge device can return a short,
deterministic anatomical zone string (about 2 KB per response). Example: `bilateral: sağ hemitoraks (radyolojik sağ),
alt zon (bazal); sol hemitoraks (radyolojik sol), üst zon (apikal) (yüksek aktivasyon alanı: %7.8)`. A text-only LLM
can use that string directly (`/predict?include_gradcam=true&gradcam_format=text`).

`gradcam_format` only changes what the **client** receives. The heatmap image is for the clinician and is never sent to the LLM; in
both modes the LLM gets the findings and the zone text. All LLM reports were generated in text mode, so there is no image-vs-text
comparison of report quality. In a small controlled experiment the zone text did not reduce unsupported locations (see Results, Phase 3 v3).

## Repository layout

| Path | Purpose |
|---|---|
| `src/classes.py` | **Class-order contract** (14 CheXpert logits; CheXpert-5 subset). No dependencies. |
| `src/dataset.py` | `CheXpertDataset` and the label policy (NaN→0, U-Ones/U-Zeros). |
| `src/model.py` | `CheXpertDenseNet121` (torchvision DenseNet-121, 14-way linear head, logits out). |
| `src/optimize.py` | Baseline ONNX export, unstructured and structured pruning, fine-tune, export. |
| `src/cam_utils.py` | Grad-CAM core, frontal/lateral view detection, connected-component anatomical zone mapping. |
| `src/clinical_prompt.py` | LLM prompt builder and output rules (shared by the API and the report validator). |
| `src/thresholds.py`, `src/paths.py`, `src/reproducibility.py`, `src/thermal.py` | Threshold metadata, data-root resolution, seeding, Raspberry Pi thermal protocol. |
| `train.py`, `evaluate.py`, `evaluate_all.py`, `predict.py`, `gradcam.py` | Training, evaluation, single-image CLI tools. |
| `benchmark_onnx.py`, `benchmark_phase2.py`, `benchmark_e2e.py` | Phase 1, 2 and 3 latency benchmarks. |
| `api/api.py`, `api/static/index.html` | FastAPI clinical inference service and web UI. |
| `scripts/` | Statistical evaluation, ONNX parity, Grad-CAM agreement, error analysis, LLM report validator. |
| `results/` | Committed thesis results (CSV/JSON). Never overwrite them with throwaway runs: use a new `--tag`. |
| `docs/` | Static results dashboard (GitHub Pages), built from `results/` by `docs/build.py`. |

## Setup

Python 3.12 is the tested version.

```bash
git clone https://github.com/Bitirme-tezi2026/edge-ai-medical-vision.git
cd edge-ai-medical-vision
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# CUDA machines (RTX 3080, DGX Spark): install the CUDA build of PyTorch first, for example
#   pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# GPU inference: replace onnxruntime with onnxruntime-gpu (same version).
```

Platform notes:

- **Raspberry Pi 4 (aarch64, CPU only).** Use the CPU `onnxruntime` wheel. The API imports torch **only** when Grad-CAM
  is requested, so pure-inference serving runs without loading it. Grad-CAM on structured models also needs `torch-pruning`.
- **DGX Spark (ARM64 + CUDA).** Install the ARM64 CUDA builds of PyTorch and onnxruntime-gpu that match the system CUDA.
  The local LLM is served by Ollama (`LLM_MODEL_NAME=qwen3.5:9b`).
- Run every script from the repository root (they import `src.*` as a package).

## Data and weights

**Dataset.** CheXpert-v1.0-small (Stanford ML Group). It is distributed under the
[Stanford University Dataset Research Use Agreement](https://stanfordmlgroup.github.io/competitions/chexpert/) and
is **not** included here. Download it yourself and point the scripts at it:

```bash
export CHEXPERT_DATA_ROOT=/path/to/CheXpert-v1.0-small   # contains train.csv, valid.csv, train/, valid/
# or pass --data-root /path/... to any CLI script (default fallback: ./data)
```

CSV paths have their `CheXpert-v1.0-small/` prefix stripped before they are joined to the data root.

**Weights** are gitignored. They are produced by `train.py` and `src/optimize.py`, and the scripts expect this layout:

```
checkpoints/best_densenet121.pth          # baseline state_dict (keys prefixed "densenet.")
weights/baseline_densenet121.onnx
weights/structured_{20,40,60}.onnx        # channel-pruned (physically smaller)
weights/structured_{20,40,60}_full.pth    # whole pickled pruned model (needs torch-pruning to load)
weights/unstructured_{20,40,60}.onnx      # zeroed weights, dense storage
weights/unstructured_{20,40,60}.pth       # state_dict
```

If the weights are published as a release asset, check the CheXpert Research Use Agreement first, because it governs
derived models.

**Independent test set (optional).** Images, labels and radiologist segmentations come from
[CheXlocalize](https://github.com/rajpurkarlab/cheXlocalize) (Stanford AIMI, registration required). `--ext-root` is the folder that
contains `CheXpert/` and `CheXlocalize/`. The data is licensed: do not commit images, labels or per-image results. Please cite
Saporta et al., *Nature Machine Intelligence* 4, 867–878 (2022), <https://doi.org/10.1038/s42256-022-00536-x>.

## Runbook

```bash
# --- Training and compression (CUDA + AMP assumed; SEED env var, default 42) ---
python train.py
python -m src.optimize

# --- Accuracy ---
python evaluate.py --model-path weights/structured_60.onnx --output-json results/thresholds.json
python evaluate_all.py                                   # all weights/*.onnx -> accuracy_summary.csv, per_class_auroc.csv
python scripts/statistical_eval.py --output-dir results/stats        # bootstrap CI, DeLong, ECE (no retraining)
python scripts/verify_onnx_parity.py --num-images 50                 # PyTorch vs ONNX max |Δlogit|, |Δprob|
python scripts/error_analysis.py --output results/error_analysis_<new>.csv   # missed findings / false alarms, baseline vs s60
python scripts/eval_cam_agreement.py --pruned-ckpt weights/structured_60_full.pth \
       --output results/cam_agreement_structured60.csv               # baseline vs pruned Grad-CAM IoU (202 frontal)

# Independent test set (CheXlocalize download, see "Data and weights"); refuses to overwrite existing results
python scripts/external_test_eval.py --stage parity --ext-root <chexlocalize_root> --output-dir results/<new>   # image-size check
python scripts/external_test_eval.py --stage test --ext-root <chexlocalize_root> --output-dir results/<new>     # AUROC, fixed thresholds
python scripts/external_test_eval.py --stage cam --ext-root <chexlocalize_root> --output-dir results/<new>      # Grad-CAM vs. radiologists

# --- Phase 1: pure inference (each model in an isolated subprocess, peak RSS) ---
python benchmark_onnx.py --device cpu --threads 4 --tag rpi4_v2

# --- Phase 2: local end-to-end, no HTTP ---
python benchmark_phase2.py --model weights/structured_60.onnx --device cpu --tag desktop_cpu_v2_structured60

# --- Phase 3: HTTP serving ---
ONNX_MODEL_PATH=weights/structured_60.onnx uvicorn api.api:app --host 0.0.0.0 --port 8000   # UI at /, Swagger at /docs
python benchmark_e2e.py --url http://127.0.0.1:8000 --tag local_rtx3080_v2_gradcam_text_structured60 \
       --gradcam --gradcam-format text
python benchmark_e2e.py --url http://<pi-ip>:8000 --remote-thermal --tag rpi4_e2e_v2_remote_structured60
LLM_MODEL_NAME=qwen3.5:9b LLM_TIMEOUT_S=300 uvicorn api.api:app --port 8000 &
python benchmark_e2e.py --url http://127.0.0.1:8000 --gradcam --gradcam-format text --report --timeout 360 \
       --warmup 10 --max-images 30 --tag dgxspark_e2e_v3_llm_text_structured60 \
       --save-responses results/dgxspark_llm_responses_v3.jsonl
python scripts/validate_llm_reports.py results/dgxspark_llm_responses_v3.jsonl \
       --output results/llm_report_validation_dgxspark_v3.csv

# --- Dashboard (CI rebuilds, verifies and deploys it on every push to main) ---
python docs/build.py && python docs/verify.py
```

Benchmark tags **must** start with `rpi4`, `desktop_cpu`, `local_rtx3080`, `rtx3080` or `dgxspark`, otherwise
`docs/build.py` fails. `benchmark_e2e.py` and `validate_llm_reports.py --output` refuse to overwrite existing result files.

### API configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ONNX_MODEL_PATH` | `weights/structured_60.onnx` | Served model. A missing file makes startup fail. |
| `THRESHOLDS_PATH` | `results/thresholds.json` | Optimal-F1 thresholds. A warning is logged if they were calibrated for a different model. |
| `PTH_CHECKPOINT_PATH` | `checkpoints/best_densenet121.pth` | Baseline checkpoint (Grad-CAM fallback). |
| `GRADCAM_MODE` / `GRADCAM_CHECKPOINT_PATH` | `matched` / – | Grad-CAM uses the PyTorch twin of the served ONNX model (`structured_60` → `structured_60_full.pth`), falling back to baseline. |
| `LLM_API_URL`, `LLM_MODEL_NAME`, `LLM_API_KEY` | Ollama, `llama3.1:8b`, – | OpenAI-compatible chat endpoint. |
| `LLM_TIMEOUT_S`, `LLM_SEED` | `120`, `42` | LLM timeout and sampling seed (temperature 0.2). |
| `LLM_MAX_TOKENS` | `8000` | Output token limit, including reasoning tokens. Empty or truncated reports return `status: "unavailable"`. |
| `ORT_INTRA_OP_THREADS` | `0` (ORT default) | ONNX Runtime intra-op threads, reported by `/health`. |
| `MAX_UPLOAD_MB` | `15` | Upload size limit (HTTP 413 above it). Only JPEG and PNG content is decoded; anything else returns 400. |

Endpoints:

- `GET /health`: model, provider, ORT version, threads, threshold/model match, uncalibrated classes, Grad-CAM checkpoint.
- `GET /thermal`: Raspberry Pi temperature and throttle status.
- `POST /predict`: parameters `include_gradcam`, `gradcam_format=image|text`, `view=frontal|lateral` (inferred from the file
  name when omitted), `generate_report` and `target_disease`. It returns `timing_ms` with preprocess, inference,
  postprocess, gradcam, encode, llm and total_server.

## Methodology notes (read before citing numbers)

1. **The validation set has several uses.** The official 234-image `valid.csv` (200 patients) is used for checkpoint selection
   (validation loss), threshold calibration and most reporting. **Optimal F1 on it is therefore an in-sample "oracle" upper bound.**
   AUROC is threshold-free and less affected. The baseline and structured_60 were also evaluated on the independent test set. Its
   images are larger than the CheXpert-small ones: on the 234 validation images the two sizes changed CheXpert-5 AUROC by at most
   0.002, but single probabilities by up to 0.50 (`results/external_test/parity.csv`).
2. **Primary accuracy metric: CheXpert-5 mean AUROC** (Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion).
   The 13-class mean includes Lung Lesion and Pleural Other (1 positive each), so it is noisy. Fracture has 0 positives
   and is undefined. Always report the **patient-level bootstrap 95% CI** and paired **DeLong** tests from
   `scripts/statistical_eval.py`, and the per-class positive counts.
3. **Uncalibrated thresholds.** For Lung Lesion, Pleural Other and Fracture the F1 sweep never rises above 0, so the
   threshold stays at the 0.50 default. The API and `predict.py` mark these classes `"kalibre edilmedi"`.
4. **Fine-tuning confound.** Pruned models received 2 extra fine-tuning epochs and the baseline did not. A same-epoch
   baseline control is listed as future work.
5. **Unstructured pruning is a control.** It zeroes weights but keeps dense storage, so the ONNX file size and latency are
   unchanged. Only structured (channel) pruning shrinks the model and speeds it up.
6. **Grad-CAM.** It is computed from the PyTorch twin of the served model on `densenet.features.norm5` (7×7 maps
   upsampled). Zone mapping assumes PA/AP frontal geometry: lateral views return
   `"lateral görüntü, zon eşlemesi uygulanmaz"`. Up to two connected high-activation regions are reported, and two
   regions on opposite sides are labelled `bilateral`. The coverage percentage comes from an upsampled 7×7 map, so read
   it as a coarse value.
7. **Benchmarks.** Batch size 1 with warm-up runs.
   - On the Raspberry Pi, every model waits until the CPU is below 60 °C, and the `vcgencmd get_throttled` status is
     reported (`--remote-thermal` does this through `/thermal` when the client is remote).
   - Phase 1 measures each model in a fresh subprocess, which reports its own peak RSS: `/proc/self/status` VmHWM on
     Linux and `peak_wset` on Windows (`ru_maxrss` is not used because it inherits the parent's peak across `exec`).
     `process_ram_mb` is that peak and `model_ram_delta_mb` is peak minus pre-session RSS. GPU memory is not included.
   - ORT version and thread count are recorded in the CSVs.
   - Phase 3 rows recorded before the timing change counted Grad-CAM and LLM time as "network" and are not comparable
     with v2 rows.
8. **Determinism.** `train.py` and `src/optimize.py` seed Python, NumPy and PyTorch (`SEED`, default 42). The committed
   checkpoints predate this, so they come from a single unseeded run.
9. **Not measured.** Power consumption, GPU memory, clinical correctness of the reports (no physician review), latency over a real network, concurrent users,
   performance on data from another hospital, and day-to-day variation of the Phase 3 runs.

## Hardware and software environment

| Tier | Device | Execution provider | Notes |
|---|---|---|---|
| Edge | Raspberry Pi 4 Model B, 2 GB RAM, Cortex-A72 ×4 @ 1.5 GHz | ONNX Runtime CPU | Headless over SSH; thermal-gated benchmarks |
| Desktop CPU | AMD Zen 2 desktop CPU (x86-64) | ONNX Runtime CPU | Windows |
| Desktop GPU | NVIDIA GeForce RTX 3080 (10 GB) | ONNX Runtime CUDA | Windows; training and pruning machine |
| Server | NVIDIA DGX Spark (GB10, ARM64, unified memory) | ONNX Runtime CUDA | One unit of a shared six-unit cluster, which also serves the Ollama LLM |

Software tested: Python 3.12, PyTorch 2.5.1 (CUDA 12.1), torchvision 0.20.1, onnxruntime-gpu 1.26.0 (RTX 3080 and
desktop CPU; DGX Spark and Raspberry Pi 4 ran onnxruntime 1.32.0),
torch-pruning 1.6.1, FastAPI 0.142. Exact pins are in `requirements.txt`. Each benchmark CSV records its own
`ort_version` and `intra_op_threads`.

## License and citation

Code: MIT (see `LICENSE`). The CheXpert data and any model trained on it are subject to the Stanford Research Use
Agreement. If you use this work, cite it through `CITATION.cff`.

This is research software for a thesis. It is **not** a medical device and must not be used for clinical decisions.
