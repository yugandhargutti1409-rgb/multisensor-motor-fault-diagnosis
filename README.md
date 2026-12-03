# Multisensor Motor Fault Diagnosis with Sensor Failure Handling

**Live browser demo:** https://motorlab-diagnosis.vercel.app — 18 held-out examples, live model inference, simulated sensor loss, and JSON export. Hosted uploads are limited to 2.9 MB; use the local app for larger recordings. Deployment source and data attribution are in `deploy/vercel/`.

Bearing-fault diagnosis from **vibration + motor-current** signals (Paderborn KAt bearing dataset),
with an explicit **sensor-quality layer**, **validation-calibrated routing to fallback models**, and
**inspection requests** when no usable sensor or no confident prediction is available.

Research question (treated as a hypothesis, negative results allowed):
> Does sensor-masked multisensor learning, combined with a validation-calibrated fallback policy,
> preserve more diagnostic performance as inputs deteriorate?

The contribution evaluated here is the **sensor-failure-handling system**. Sensor fusion and
bearing-grouped validation are standard methodology, not claimed contributions. All noise,
dropout, flatline, clipping and missing-sensor conditions are **SIMULATED** disturbances applied to
held-out test windows.

**Final status (2026-11-30): research work complete.**
| item | status |
|---|---|
| Original full study (`configs/full.yaml`: 27 bearings, 2 protocols x 6 bearing-grouped folds x 3 seeds, 29 simulated disturbance scenarios) | **complete**, 36 / 36 units |
| Matched checkpoint-selection ablation (follow-up, exploratory, protocol A) | **complete**, 18 / 18 units |
| Corrected research report | **final**: `reports/full_corrected/research_report.md` |
| Tests | 85 passed after final review fixes (`artifacts/final_fixes/verification.json`); the earlier 67-test log is preserved |
| Clean (idle-machine) latency benchmark of the corrected inference path | **pending measurement** (not training): the machine never met the idle criterion; only observed latencies under contention exist (`artifacts/benchmark_corrected/README.md`) |
| Optional future experiments (clean-only ablation variant, leave-one-bearing-out, all-condition protocol B, graded quality scores, cost-weight sensitivity) | not run; not required for the reported results |

**Post-audit corrections, same day:** an independent audit confirmed the saved results. The
following were then corrected; no model was retrained:
- the inference input contract;
- fixed-class metric definitions;
- decision-cost reporting;
- honest variability labels;
- documentation.

The corrected report is generated from the same saved counts into
`reports/full_corrected/`. The original `reports/full/` and `reports/research_report.md` are kept
unchanged for comparison. No previously reported number changed; see
`reports/full_corrected/changes_vs_original.md`.

**Final code-review fixes:** inference versions distinguish the active bundle from reused model
sources; request counts are validated strictly; the exact raw-input minimum is 17,661 samples at
64 kHz; benchmark process sampling discovers new arrivals. New data audits and cache reuse validate
source contents and exclusion metadata. Historical caches require a one-time verified provenance
sidecar (see `docs/reproducibility.md`); existing experiment artifacts are preserved. No research
registration is claimed for the original planned study.

**Headline measured findings** (protocol A, unseen bearings, system macro-F1; details and uncertainty
in the corrected report):
- Sensor-masked fusion beat standard fusion with the same architecture:
  - clean: 0.627 vs 0.588;
  - current sensor unavailable: 0.645 vs 0.585.

  Caveats:
  - The two models also used different checkpoint-selection objectives. A follow-up matched-selection
    ablation (protocol A, run after the test results were seen, so exploratory) kept most of the gain:
    clean +0.035, current missing +0.054 macro-F1, every fold favouring masked fusion; vibration missing
    inconclusive. See `reports/ablation_matched_selection/` and §8 of the corrected report.
  - Gains are small relative to the bearing-to-bearing spread (between-fold SD 0.11-0.13, with seeds
    averaged within each fold).
- The best clean model was a random forest on combined hand-crafted features (0.693), but it
  collapsed under simulated current noise (0.499 at 20 dB SNR).
- The quality gate helped for dead sensors (flatline) and hurt for partially informative ones
  (dropout, clipping).
- Abstention is a trade-off:
  - On clean test sets it lowered coverage (0.81) and system macro-F1 (0.598 -> 0.540).
  - It lowered the configured, **assumed** decision cost (inspection 0.25, error 1, +1 for a missed
    fault) from 0.517 to 0.462 (protocol B: 0.941 -> 0.831).
  - On protocol A that gain is about what random abstention at the same coverage would give; on
    protocol B the policy is worse than random.
  - Inspecting every window would cost 0.25, less than any model.
  - It is therefore no evidence of trustworthy uncertainty.

  Hypothesis: **modestly supported for masking (matched-selection follow-up, exploratory); not supported
  as evidence of a reliable calibrated fallback/abstention policy.**
- A held-out operating condition (900 rpm, protocol B) cut all models sharply (masked fusion
  0.571 → 0.391).

* Results & interpretation (corrected): [`reports/full_corrected/research_report.md`](reports/full_corrected/research_report.md);
  original: [`reports/research_report.md`](reports/research_report.md)
* Generated tables/figures (corrected): [`reports/full_corrected/results.md`](reports/full_corrected/results.md);
  original: [`reports/full/results.md`](reports/full/results.md); before/after:
  [`reports/full_corrected/changes_vs_original.md`](reports/full_corrected/changes_vs_original.md)
* Data audit: [`docs/data_audit.md`](docs/data_audit.md) · Data card: [`docs/data_card.md`](docs/data_card.md) ·
  Model card: [`docs/model_card.md`](docs/model_card.md) · Reproducibility & limitations: [`docs/reproducibility.md`](docs/reproducibility.md)
* Progress log: [`PROGRESS.md`](PROGRESS.md)

## Browser interface (local)

Double-click `Open Motor Diagnosis.cmd` in the project folder. It starts the saved-model service
in the background and opens **http://localhost:8501**; your other PowerShell sessions can keep
running. It requires the local `artifacts/runs/full` checkpoints and dataset, which are excluded
from the public source checkout. No new dependencies or training are needed.

Select a held-out example recording or upload a Paderborn-format `.mat` file, set sensor
availability and click **Run diagnosis**. Sensor loss is simulated. The page shows recording
summary, window class scores, routes, signal previews and inspection requests, with a JSON download.
Only loopback connections are accepted; it is not publicly hosted.

For an explicit foreground launch: `.venv\Scripts\python -m motor_fault.web` from the project root.
Background-service logs and its process ID are in `artifacts/web/`.

## Python setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e .[test]
```

## Data

```powershell
.venv\Scripts\python scripts\download_paderborn.py --bearings all
```
Downloads the 32 official archives (~5.1 GB, ~20 GB extracted) from
`https://groups.uni-paderborn.de/kat/BearingDataCenter/` into `data/raw/paderborn/` (git-ignored,
treated as immutable). License: CC BY-NC 4.0; cite Lessmeier et al. (2016) and the KAt-DataCenter.

## Pipeline (one CLI)

```powershell
.venv\Scripts\python -m motor_fault audit-data --config configs/full.yaml   # manifest + audit tables
.venv\Scripts\python -m motor_fault prepare    --config configs/full.yaml   # decimate/align cache + splits
.venv\Scripts\python -m motor_fault train      --config configs/full.yaml   # RF + CNN models (resumable)
.venv\Scripts\python -m motor_fault calibrate  --config configs/full.yaml   # routes/T/thresholds on VALIDATION
.venv\Scripts\python -m motor_fault evaluate   --config configs/full.yaml   # simulated disturbances on TEST
.venv\Scripts\python -m motor_fault benchmark  --config configs/full.yaml --out artifacts/benchmark_corrected/<name>.json   # params/size/latency/memory (never overwrites the historical benchmark.json)
.venv\Scripts\python -m motor_fault report     --config configs/full.yaml --out reports/full_corrected   # tables + figures
.venv\Scripts\python -m motor_fault predict    --config configs/full.yaml --mat data/raw/paderborn/extracted/KA09/N15_M07_F10_KA09_1.mat --drop-current
```
`report` refuses to overwrite a report made with the pre-correction definitions (use `--out`).
`predict` input contract: see `docs/model_card.md` (both sensors may be dropped; short recordings
and unsupported sampling rates give a structured inspection result or an actionable error).
`run` = train + calibrate + evaluate. `MOTOR_FAULT_THREADS=<n>` overrides the torch thread count
(speed only). `bash scripts/status.sh` shows progress of a running study. `--protocols A` / `--folds 0,1` restrict a stage; finished
units (`done.json`) are skipped, so an interrupted run resumes with the same command.

Configs: `configs/smoke.yaml` (deterministic **synthetic** fixture, ~1 min; pipeline check only),
`configs/dev.yaml` (12-bearing real subset, quick), `configs/full.yaml` (27 bearings of the 3-class task:
6 healthy, 12 outer ring, 9 inner ring; 5 combined-damage bearings excluded),
`configs/ablation_matched_selection.yaml` (matched checkpoint-selection ablation, RUN as a follow-up:
`reports/ablation_matched_selection/`), `configs/ablation_matched_selection_clean_only.yaml` (prepared, not
run). Commands in `docs/reproducibility.md`. Corrected-path resource benchmark (observed latency under
contention; the clean idle-machine measurement is pending): `artifacts/benchmark_corrected/`.

## Tests

```powershell
.venv\Scripts\python -m pytest
```
Focused tests: split disjointness/impossible splits, train-only normalization, paired-window
alignment, degenerate-signal features, model shapes, modality masks and NaN isolation, both-sensors
missing, exact SNR, deterministic disturbances, routing/abstention, metric denominators,
checkpoint round-trip, Paderborn .mat/fact-sheet parsing, CLI end-to-end smoke run, inference input
contract (both sensors absent, short/empty/non-finite modality, batch mismatch, short recording,
sampling-rate validation, raw windows identical to the training cache, CLI sensor drops), fixed
task-class metrics, decision cost, between-fold SD, checkpoint-selection rules.

## Layout

```
configs/                 smoke / dev / full YAML
src/motor_fault/
  data/                  Paderborn reader, fact-sheet parser, manifest, audit, splits, synthetic fixture
  preprocessing/         anti-aliased decimation, windowing, config-keyed cache, train-only standardizer
  features/              documented signal features + random-forest baselines
  models/                compact 1D CNNs (unimodal, fusion with availability indicators)
  training/              training loop with whole-modality masking, checkpoints
  calibration/           temperature scaling (validation only)
  disturbances/          seeded simulated-disturbance engine
  policy/                sensor-quality checks, routing/inspection policy and its calibration
  evaluation/            experiment runner, metrics, resource benchmark
  inference/             deployable fallback bundle, single-recording prediction
  reporting/             aggregation, tables, figures
tests/  scripts/  docs/  reports/  artifacts/ (git-ignored run outputs)
```
