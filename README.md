# Multisensor Motor Fault Diagnosis with Sensor Failure Handling

A reproducible PyTorch and scikit-learn research project combining vibration and motor-current
signals for bearing-fault diagnosis, with sensor masking, quality checks, fallback models, and
inspection requests when inputs are unusable or confidence is insufficient.

## Research question

Does multisensor learning preserve diagnostic performance when a sensor becomes unavailable or
its readings deteriorate? All introduced noise, dropout, flatline, clipping and missing inputs
are **simulated disturbances**. Fusion and bearing-grouped evaluation are established methods;
this project evaluates the sensor-failure-handling system and its limitations.

## Measured results

Paderborn data: 27 bearings, 2,103 usable recordings and 31,545 windows. The primary study uses
six bearing-disjoint outer folds and three training seeds. Protocol B additionally holds out
the 900-rpm operating condition. The full study completed 36 units; a follow-up matched-selection
ablation completed 18 units.

| Input, protocol A | Standard fusion, original selection | Standard fusion, matched selection | Masked fusion |
|---|---:|---:|---:|
| Both sensors, clean | 0.588 | 0.593 | 0.627 |
| Current unavailable | 0.585 | 0.591 | 0.645 |
| Vibration unavailable | 0.386 | 0.398 | 0.438 |

Values are pooled macro-F1, averaged over three seeds. Original selection differed between fusion
models; the matched-selection experiment is **exploratory**, designed after viewing original test
results. Masking gains remain modest, and vibration-missing results are inconclusive when fault
recall and variability are considered.

- The combined-feature random forest was the best clean model: **0.693 macro-F1**.
- Binary quality gating helped flatline failures but hurt partially informative corrupted inputs.
- Abstention reduced coverage and system macro-F1 while improving an **assumed** decision cost.
  Its confidence score did not reliably identify errors on unseen bearings.
- Performance dropped under the unseen operating condition. No industrial-reliability claim is made.
- A clean corrected-path latency measurement remains pending; existing latency measurements and
  their contention caveats are documented in the report.

![Clean held-out bearing performance](reports/full_corrected/fig_clean_A.png)

Read the [corrected research report](reports/full_corrected/research_report.md),
[generated tables and figures](reports/full_corrected/results.md), and
[matched-selection comparison](reports/ablation_matched_selection/ablation_comparison.md).

## Models and pipeline

```mermaid
flowchart LR
  R[Paired raw recordings] --> P[Aligned preprocessing and windows]
  P --> F[Signal features and random forests]
  P --> N[Unimodal CNNs and fusion CNNs]
  N --> M[Training with sensor masks]
  P --> Q[Sensor quality checks]
  Q --> D[Validated model routing]
  N --> D
  D --> O[Diagnosis or inspection request]
```

The implementation provides three feature baselines, vibration-only/current-only CNNs, standard
fusion, masked fusion, validation-only calibration, deterministic disturbance generation, and
per-bearing reporting. Learned normalization is fitted only on training bearings.

## Installation

Python 3.11 is recommended. Training and validation were run on CPU.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e ".[test]"
.venv\Scripts\python -m pytest
```

On Linux/macOS, substitute `.venv/bin/python`. The complete local research workspace passed
**85 tests**. Tests requiring private local experiment artifacts are skipped in a source-only
checkout; the end-to-end synthetic integration tests need no downloaded dataset.

## Run without downloading the real dataset

```powershell
.venv\Scripts\python -m motor_fault audit-data --config configs/smoke.yaml
.venv\Scripts\python -m motor_fault prepare --config configs/smoke.yaml
.venv\Scripts\python -m motor_fault run --config configs/smoke.yaml
.venv\Scripts\python -m motor_fault report --config configs/smoke.yaml --out reports/smoke_local
```

This generates a **synthetic fixture for pipeline checks**, not evidence of diagnostic accuracy.

## Reproduce the real-data study

Raw data, caches and trained weights are not distributed in this repository. Acquire the dataset
from its official source and follow its terms; see [data audit](docs/data_audit.md).

```powershell
.venv\Scripts\python scripts/download_paderborn.py --bearings all
.venv\Scripts\python -m motor_fault audit-data --config configs/full.yaml
.venv\Scripts\python -m motor_fault prepare --config configs/full.yaml
.venv\Scripts\python -m motor_fault run --config configs/full.yaml
.venv\Scripts\python -m motor_fault report --config configs/full.yaml --out reports/full_local
```

Full training is a CPU-intensive research run, not required to inspect the supplied results.
Use a new report directory to preserve the published tables. Checkpoints generated by training
are needed for real-data inference:

```powershell
.venv\Scripts\python -m motor_fault predict --config configs/full.yaml --mat data/raw/paderborn/extracted/KA09/N15_M07_F10_KA09_1.mat --drop-current
```

Use `--drop-vibration`, `--drop-current`, or both to demonstrate **simulated** sensor unavailability.
Both unavailable triggers inspection. See [model card](docs/model_card.md) for the input contract.

## Repository contents

- `src/motor_fault/`: ingestion, features, models, training, calibration, routing and evaluation.
- `configs/`: synthetic smoke, development, full study and ablation configurations.
- `tests/`: leakage, metrics, sensor handling, provenance and integration tests.
- `reports/full_corrected/`: final report and corrected metrics; historical reports are preserved.
- `reports/ablation_matched_selection/`: exploratory follow-up comparison.
- `docs/`: data card, model card, data audit and reproducibility notes.
- `artifacts/final_fixes/`: small verification summary; large experiment outputs are excluded.

Artifact-level audit scripts require the full locally generated experiment outputs. Historical-cache
adoption is only needed when restoring an older local cache; fresh runs create validated provenance.

## Limitations

Only 27 physical bearings and four laboratory operating conditions were available. Simulated sensor
disturbances do not cover actual cable, mounting or acquisition failures. Calibration uses small
validation groups. Cost weights are assumptions; exploratory p-values are uncorrected. The project
supports research and portfolio demonstration, not production maintenance decisions.

The dataset is not redistributed. Source-code licensing is not specified; dataset terms remain
separate from this repository's code and generated analyses.
