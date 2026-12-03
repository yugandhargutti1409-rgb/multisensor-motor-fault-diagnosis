# Model card: multisensor bearing-fault diagnosis with sensor-failure handling

**Status:** research prototype evaluated on a laboratory benchmark (Paderborn KAt dataset).
Not validated for industrial use. Measured results (corrected 2026-11-30; same saved outputs, corrected
metric definitions and interpretation): `reports/full_corrected/research_report.md`,
`reports/full_corrected/results.md`. The original report is kept in `reports/research_report.md`.

## Task
Window-level (0.256 s) classification of a 6203 ball bearing's condition into
{healthy, outer-ring damage, inner-ring damage} from one vibration channel and two motor phase
currents, sampled synchronously at 64 kHz and decimated to 16 kHz. Recording-level output in
`predict` = majority vote over accepted windows (or inspection if most windows abstain).

## Components
| component | details |
|---|---|
| quality layer | per modality: unavailable, bad length, non-finite, flatline, long constant run, clipping, RMS outside training range (thresholds fitted on training windows) |
| RF baselines | 300-tree random forests (balanced class weights) on documented features (RMS, std, p2p, crest, skew, kurtosis, spectral entropy, dominant frequency, 6 band-energy fractions) per channel; vibration (14 features), current (28), combined (42) |
| CNN encoders | Conv(k64,s8,16) -> Conv(k9,32) -> Conv(k9,64) -> Conv(k9,64) with BN/ReLU/max-pool, global average pool -> 64-d |
| cnn_vib / cnn_cur | one encoder + MLP head (64 -> 3); 65,635 / 66,659 parameters |
| fusion_std / fusion_masked | two encoders; embeddings x availability indicators, concatenated with the indicators, MLP head; 132,163 parameters each (identical architecture) |
| masking (fusion_masked only) | per training example: both present 50 %, vibration absent 25 %, current absent 25 %; absent = zeros in normalized units + indicator 0 |
| calibration | one temperature per route, fitted on validation NLL |
| policy | routes selected per sensor state by validation macro-F1; confidence threshold per state chosen on validation to minimize cost (error 1, fault accepted as healthy +1, inspection 0.25) subject to coverage >= 0.7; optional expert-conflict rule enabled only if it lowers validation cost |

## Training
Adam (lr 1e-3, weight decay 1e-4), batch 128, class-weighted cross-entropy, at most 25 epochs,
early stopping (patience 5) on validation macro-F1 (masked fusion: mean over the three sensor
states; all other models, including standard fusion: both sensors present only). **Consequence:**
standard and masked fusion differ in training-time masking AND in the checkpoint-selection objective,
so the original difference is not attributable to masking alone. A follow-up matched-selection
ablation (`configs/ablation_matched_selection.yaml`, both fusion models selected on the three-state mean;
protocol A; run after test results were seen, so exploratory) kept most of the gap: clean 0.627 vs 0.593,
current missing 0.645 vs 0.591, vibration missing 0.438 vs 0.398 but with lower fault recall
(`reports/ablation_matched_selection/`). The clean-only variant was not run. 8 randomly chosen training windows per recording per fold. Normalization statistics are
fitted on training windows only. 3 seeds per fold.

## Inference input contract (`src/motor_fault/inference/bundle.py`)
- `predict_windows(vib, cur, vib_available, cur_available, n_requests)`: `vib` (n,1,4096) / `cur`
  (n,2,4096) at 16 kHz, or `None` when that sensor is not delivered.
- Structural errors raise `InputContractError` before anything is combined: wrong number of
  dimensions or channels, non-numeric data, batch sizes that differ between modalities (never
  truncated or re-aligned), a wrong-length availability vector, or an `n_requests` that contradicts
  the batch.
- A wrong window length (`bad_length`), an empty window (`unavailable`) or NaN/Inf samples
  (`nonfinite`) make only that modality unusable; a usable remaining modality is still used.
- With no sensor delivered, `n_requests` (default 1) results with `status = inspection_required`,
  `reason = no_usable_sensor` are returned.
- Raw recordings (`windows_from_raw`, `predict_recording`, CLI `predict`): vibration (1,N) and
  current (2,N) on one time axis; `fs_in / 16000` must be an integer (no rational resampling; only
  64 kHz was used in the study). Same decimation, 10 ms edge trim and window grid as training
  (verified sample-identical to the training cache); inference keeps every complete window, whereas
  the training cache truncated recordings to 15 windows. A recording shorter than one window after
  trimming (minimum 17,661 samples at 64 kHz) gives `recording_status = inspection_required`,
  `reason = recording_too_short` (CLI) or `ShortRecordingError` (`windows_from_raw`). Raw NaN/Inf in
  one modality marks only that modality `nonfinite`. CLI `--drop-vibration` / `--drop-current` work
  singly and together (both dropped: one inspection result per window).
- Valid, correctly shaped inputs give the same predictions as before the contract was introduced
  (`artifacts/corrections/bundle_reference_compare.json`), and the bundle reproduces the saved
  `sys_full` counts exactly on real test units (`artifacts/corrections/bundle_vs_saved_counts.json`).

## Inference output
`status` (prediction | inspection_required), `predicted_class` (or null), class probabilities,
selected route, sensor availability, sensor-quality flags, confidence (max temperature-scaled
softmax), reason, and version info (policy version, run name, protocol/fold/seed, config and split
fingerprints). The config fingerprint identifies the active bundle snapshot; per-model source
config fingerprints separately identify reused training artifacts. `n_requests` must be a
nonnegative integer; fractional counts, strings and booleans are rejected.

## Intended use
Benchmarking how much diagnostic performance a fallback policy preserves under simulated sensor
loss/corruption, under bearing-grouped evaluation.

## Out of scope / not supported by evidence
- Other machines, bearing types, sensor placements, operating conditions.
- Real sensor faults (all failures studied are simulated on recorded data).
- Severity estimation, remaining-useful-life prediction.
- Real-time / embedded suitability: latency was measured on a laptop CPU only, no target was specified.
- The confidence value is a validation-calibrated score, not a guarantee; calibration rests on 5
  validation bearings per fold.

## Measured behaviour (full study, protocol A; see `reports/full_corrected/research_report.md`)
- Clean unseen-bearing macro-F1: masked fusion 0.627, standard fusion 0.588 (between-fold SD 0.13 /
  0.11), full system 0.540 at 81 % coverage (accepted 0.604); RF combined features 0.693.
- Decision cost with the frozen, ASSUMED weights (inspection 0.25, error 1, +1 for a fault accepted as
  healthy): routing without abstention 0.517 -> full system 0.462 (protocol B: 0.941 -> 0.831).
  Abstention trades coverage and system macro-F1 for this lower cost; on protocol A the gain is about
  what abstaining at random at the same coverage would give (0.466), on protocol B the policy is worse
  than that reference (0.817). Inspecting every window would cost 0.25, less than any model.
- The temperature-scaled confidence did not rank errors on unseen bearings: accepted error 0.409 at
  full coverage vs 0.405 at 62 % coverage on clean data. Some fitted temperatures hit the bound of 20.
- With the 900-rpm condition unseen (protocol B), masked fusion dropped to 0.391.

## Known failure modes (see report for measured evidence)
- Additive noise and other plausible-looking degradations are not detected by the quality layer and
  pass to the models unflagged ("undetected degradation").
- Bearing-to-bearing variation is large relative to class differences; per-bearing accuracy varies
  strongly.
- Healthy-class estimates rest on 6 physical bearings.
