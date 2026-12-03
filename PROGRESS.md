# Progress log

Concise record of milestones (dates are local machine time).

## 2026-11-30
- Environment audited: Windows 11, Python 3.11.9, Intel i7-1260P (16 logical CPUs), 16 GB RAM,
  no CUDA GPU (Intel Iris Xe only), 256 GB free on D:. Repository was empty.
- Created `.venv` with CPU PyTorch + numpy/scipy/scikit-learn/pandas/matplotlib/pyyaml/psutil/pypdf.
- Verified the official Paderborn KAt-DataCenter directory listing (32 archives, ~5.1 GB) and the
  documentation pages (operating conditions, license CC BY-NC 4.0, citation).
- Downloaded K001 + KA01 first, inspected the real .mat structure (X/Y struct, shared 64 kHz
  `HostService` raster for vibration_1 / phase_current_1 / phase_current_2) and fact-sheet PDFs.
- Started the full download (resumable `curl -C -`), extracted with Windows `tar.exe` (libarchive).
- Implemented the package (`src/motor_fault`), CLI, synthetic fixture, and 33 focused tests (all pass).
- Synthetic smoke workflow (`configs/smoke.yaml`) runs end to end: audit -> prepare -> train ->
  calibrate -> evaluate -> benchmark -> predict -> report.
- Fact-sheet anomaly found: KA08 Component row reads "AR" (German Aussenring) instead of "OR";
  mapped explicitly to OR and recorded in the manifest (`factsheet_anomalies`).
- Throughput measured: ~5 s/epoch (unimodal CNN) and ~11 s/epoch (fusion) for 12k windows at 8 threads.
- Real-data dev run (`configs/dev.yaml`, 12 bearings, 1 training bearing/class) executed end to end;
  near-chance scores as expected for that size (pipeline verification only).
- Timing finding: HostService timestamps are quantized host-clock ticks and some files hold up to
  ~14 % more samples than 4 s x 64 kHz with bursts of short timestamp steps. Nominal 64 kHz used;
  recordings whose timestamp-derived rate deviates > 3 % are excluded and listed (56 of 2160 in the task).
- Label finding: fact sheets of KI04 and KI14 list damage on both rings -> "combined", excluded from
  the 3-class task with KB23/KB24/KB27. Primary task: 27 bearings (6 healthy, 12 OR, 9 IR).
- Data defect: `KA08/N15_M01_F10_KA08_2.mat` cannot be parsed by scipy; byte-identical on
  re-extraction -> recorded as unreadable and excluded.
- Full audit + cache: 2103 recordings, 31545 windows (15 x 0.256 s per recording, 16 kHz).
  Split fingerprint 217276c1e8ba867a (6 bearing-grouped outer folds).
- Launched full study: protocol A and protocol B as two parallel processes (6 threads each),
  3 seeds x 6 folds each.
- Evaluation restructured to be scenario-major across seeds (disturbance, quality, features, RF
  computed once per scenario). Verified on the smoke run: 0 differing count rows vs. the old loop.
- CPU contention: an unrelated pipeline from another project was running concurrently with many
  worker processes. With 6 torch threads per run, epochs slowed 4-30x (oversubscription). Both runs
  were restarted with `MOTOR_FAULT_THREADS=3` (speed only; the config fingerprint is unchanged and the
  thread count is recorded per model in `train_info`). Completed checkpoints were reused.
- Full study finished at 09:51 (protocol B at 08:34; protocol A fold 5 ran in a parallel process).
  36/36 units evaluated. Benchmark run on the idle machine (1 thread, batch 1).
- Report generated from saved outputs (`reports/full/`), incl. paired per-bearing comparisons.
  Research report written (`reports/research_report.md`).
- `predict` now reports whether the recording's bearing was in the bundle's train/val/test split.

## 2026-11-30 (later) — corrections after the independent audit
- An independent audit (`scripts/audit_saved_run.py`, evidence in `artifacts/independent_audit/`)
  confirmed 36 units, 144 checkpoints and the headline scores. It found inference failure modes and
  reporting issues. Fixed without retraining:
  - inference input contract (`bundle.py`, CLI `predict`); raw windows now use the training edge trim;
  - fixed task-class accepted macro-F1; decision cost reported; genuine between-fold SD
    (the old pooled "fold SD" renamed);
  - abstention reinterpreted as a cost / coverage trade-off, with a random-abstention reference;
  - docs reconciled (27 bearings; 3 % timestamp-rate rule);
  - masking-vs-selection confound documented.
- Matched checkpoint-selection ablation prepared (configs + `scripts/seed_ablation_run.py`) and
  exercised on the synthetic fixture only; the real experiment was not launched.
- Verification:
  - 63 tests pass;
  - fresh synthetic smoke workflow in `artifacts/corrections/smoke_verify/`;
  - valid-input bundle predictions identical before and after the fix;
  - bundle replay equals the saved sys_full counts on two real units;
  - the re-run audit passes 7955/7955 checks.
- Corrected report: `reports/full_corrected/` (no previously reported value changed).

## 2026-11-30 (evening) — matched checkpoint-selection ablation (follow-up, exploratory)
- Config `configs/ablation_matched_selection.yaml` frozen (`artifacts/ablation_matched_selection_freeze/`),
  seeded from `artifacts/runs/full` (70 files, SHA-256 identical before and after the run), run on
  protocol A: 18 / 18 units, only standard fusion retrained, all with the three-state objective.
- Result: matched selection moved standard fusion by +0.005-0.012 macro-F1; masked fusion keeps most of
  its advantage on clean (+0.035) and current-missing (+0.054) inputs, all 6 folds; vibration-missing
  inconclusive. Report: `reports/ablation_matched_selection/`; corrected research report §8 updated.
- Resource benchmark re-run on the corrected inference path (`artifacts/benchmark_corrected/`); the machine
  was shared with an unrelated CPU-heavy process, so latencies are observed values under contention.
- Clean-only ablation variant and the full study were NOT re-run.

## 2026-11-30 (night) — final status
- **Complete research work:** original full study 36 / 36 units; matched-selection ablation 18 / 18 units
  (exploratory follow-up). No training was launched or repeated after the ablation.
- **Pending measurement (not training):** clean idle-machine latency benchmark of the corrected
  inference path. The idle-gated waiter (`scripts/benchmark_when_idle.py`, criterion unchanged) saw 0 of
  370 idle windows between 16:19 and 19:35 because another project's process kept one core busy
  (75-100 %); it was stopped by request and one final ~2 min attempt also exited without measuring.
  No `*_idle.json` exists. Only the historical (old path) and contended corrected-path latencies exist.
- Corrected research report finalized: original-study vs exploratory findings separated, abstention
  coverage / macro-F1 / assumed-cost trade-off stated, latency labelled "observed latency under
  contention", benchmark limitation stated, résumé lines limited to measured results.
- Tests: 67 passed (`artifacts/benchmark_corrected/pytest_final.log`).
- Optional future experiments (not run): clean-only ablation variant, leave-one-bearing-out,
  all-condition protocol B, graded quality scores, cost-weight sensitivity.

## 2026-11-30 — final review issues resolved
- Bundle identity now hashes the active config snapshot; each model's original training-config
  fingerprint is reported separately. Reused checkpoints are not edited.
- Request counts must be nonnegative integers. The exact raw minimum uses the ceiling output
  length of polyphase decimation (17,661 samples at 64 kHz); boundary regressions cover three rates.
- Removed unsupported research-registration wording from the corrected report.
- New manifests store source SHA-256 digests and a version-2 fingerprint covering exclusion metadata.
  Cache reuse validates source bytes, selection metadata, reader/filter code and cached files.
  Historical paths/fingerprints remain addressable. An explicit migration verifies every retained
  recording sample-for-sample before adding provenance.json; full (2,103 recordings), development
  (229) and smoke (108) caches passed. No historical arrays, manifests or checkpoints were rewritten.
- The benchmark sampler refreshes its process inventory during measurement while preserving
  existing primed counters and observations.
- Tests: 85 passed in the full suite; the five cache tests passed again after adding compatibility
  for older manifests without the readable column. The original-study audit passed 7,955 checks
  again with zero failures, including checkpoint replays and unchanged headline scores.
- Evidence is written separately under artifacts/final_fixes/. No real-data training was launched.
- A real-bundle benchmark integration check completed with route/load recording in
  artifacts/final_fixes/benchmark_observed.json. It ran concurrently with artifact verification and
  is explicitly not an idle-machine latency measurement. Historical benchmark files are unchanged.

## 2026-12-03 — local browser workspace
- Added a loopback-only browser interface at localhost:8501 using the existing saved bundle.
- Supports held-out examples, Paderborn .mat uploads, simulated missing sensors, class scores,
  signal previews, per-window decisions and JSON export. Does not train or modify models.
- Added a double-click launcher that starts a separate background process, preserving other
  PowerShell work. Model/data files remain local; no cloud publication was performed.

## 2026-12-03 — Vercel deployment
- Published https://motorlab-diagnosis.vercel.app with Python serverless functions and live ONNX CPU inference. No retraining.
- Exported three saved models and bundled 18 preprocessed held-out examples with Paderborn CC BY-NC 4.0 attribution. Hosted uploads are limited to 2.9 MB; local upload support remains available.
- Verified 72 local equivalence cases / 1,080 window decisions: zero decision mismatches, maximum probability difference 9.54e-7.
- Unauthenticated production health, catalog and all four availability states passed; clean diagnosis and current-missing fallback also checked in Chrome.
- Evidence: artifacts/vercel_validation/equivalence.json and production.json. Deployment source: deploy/vercel; original research artifacts were preserved.
