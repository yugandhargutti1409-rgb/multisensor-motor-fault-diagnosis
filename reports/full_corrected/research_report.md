# Multisensor Motor Fault Diagnosis with Sensor Failure Handling — research report (corrected)

**This is the corrected version (2026-11-30) of `reports/research_report.md`.** The original is kept
unchanged for comparison. No model was retrained and no test data were re-evaluated. Every number
here is regenerated from the saved confusion counts of the same 36 evaluation units
(`artifacts/runs/full/protocol_*/fold_*/seed_*/counts.csv.gz`) by
`python -m motor_fault report --config configs/full.yaml --out reports/full_corrected`.
An independent audit confirmed the saved counts, checkpoints and headline scores. Tables:
`reports/full_corrected/results.md`. Before/after: `reports/full_corrected/changes_vs_original.md`.

**Update (same day): two follow-up measurements were added and are labelled as such.**
- §8: the matched checkpoint-selection ablation was RUN (protocol A, 18 / 18 units). It is a follow-up,
  exploratory experiment designed after the test results had been examined. Only standard fusion was
  retrained; every other number in §1-§7 still comes from the original 36 units.
- §5.8: the resource benchmark was re-run on the corrected inference path, on a machine shared with an
  unrelated CPU-heavy process; those latencies are observed latencies under contention (see §5.8).

**Final status (2026-11-30).** Research work is complete: original study 36 / 36 units, matched-selection
ablation 18 / 18 units. One measurement remains **pending**: a clean (idle-machine) benchmark of the
corrected inference path. Every attempt to reach the pre-set idle criterion failed because another
project's process kept one core busy, so no clean figure exists (§5.8). This is a pending measurement,
not pending training.

**How to read this report.**
| source | what it is | where |
|---|---|---|
| Original planned study (36 units, protocols A/B/C; no research registration claimed) | the primary evidence | §1-§7 |
| Matched-selection ablation (18 units, protocol A) | follow-up, **exploratory**: designed after test results were seen | §8 only; mentioned in §5.2 / §6 only where labelled |
| Resource measurements | historical (old path, uncontended) and corrected-path **observed latency under contention** | §5.8 |

## 0. What was corrected
| issue | correction | effect on reported numbers |
|---|---|---|
| Accepted macro-F1 averaged only over classes with accepted true windows. | Defined over the fixed 3 task classes (zero division → 0; undefined when nothing is accepted). The old quantity is kept as `accepted_macro_f1_supported_classes`. | **None changed.** All 384 pooled rows and all per-fold, per-condition and paired tables are identical: in every saved scenario each class kept at least one accepted window. |
| "Fold SD" pooled all 18 (fold, seed) units. | Renamed "fold-seed unit SD". Added the genuine **between-fold SD**: average each fold's 3 seeds first (they share the same test bearings), then take the sample SD over the 6 folds. | The value labelled "fold SD" is unchanged under its new name. The between-fold SD differs from it in 354 of 384 rows (largest difference 0.081). |
| Abstention was judged on macro-F1 although the policy optimised decision cost. | Decision cost, computed with the frozen config weights, is now reported next to system macro-F1, accepted macro-F1, coverage, inspection rate, false alarms and faults accepted as healthy. | New column; no existing value changed. |
| Masked vs standard fusion was described as differing only in masking. | The two models also used different checkpoint-selection objectives. Wording corrected; the matched ablation has since been run (§8). | Wording only in §1-§7; the follow-up result is in §8. |
| Inference input handling (bundle / CLI). | Input contract defined and enforced (`src/motor_fault/inference/bundle.py`). | Saved results come from the evaluation pipeline, so they are unaffected. On valid inputs the corrected bundle gives the same predictions as before. It also reproduces the saved `sys_full` counts exactly on two real test units. |
| Docs said 29 bearings and a 0.1 % / jitter rate rule. | Corrected to the verified 27 bearings and the 3 % timestamp-rate rule. | None. |

## 1. Research question
Does sensor-masked multisensor learning, combined with a validation-calibrated fallback policy,
preserve more diagnostic performance as inputs deteriorate? The evaluated contribution is the
sensor-failure-handling system (quality layer + routing + abstention). Vibration/current fusion and
bearing-grouped validation are standard methodology, not claimed contributions.

**Short answer: partly.**

*Original study:*
- Masked fusion scored somewhat higher than standard fusion. In the original study that comparison
  mixes training-time masking with a different checkpoint-selection objective, so the original result
  alone cannot attribute the gain to masking.
- **Abstention trade-off on clean test sets:** it lowers coverage and system macro-F1, and it lowers
  the configured decision cost.
  - Protocol A: 0.517 → 0.462. Protocol B: 0.941 → 0.831.
  - The cost weights are assumed, not established. On protocol A the cost gain is about what
    abstaining on random windows at the same coverage would give. On protocol B it is slightly
    worse than that.
  - The confidence score therefore does not demonstrably identify errors on unseen bearings.
- **Quality gate:** it helps only for gross failures (flatline).
- **Random forest:** a forest on combined hand-crafted features beats every network on clean inputs.

*Exploratory follow-up (§8, post hoc, protocol A only):*
- With matched checkpoint selection, masked fusion kept most of its advantage on clean (+0.035
  macro-F1) and current-missing inputs (+0.054); every fold favoured it. Vibration-missing was
  inconclusive. This is modest, exploratory support for a masking effect, not a confirmatory result.

## 2. Data and labels (verified; `docs/data_audit.md`)
- Paderborn KAt bearing dataset (Lessmeier et al., PHM Society European Conference 2016;
  CC BY-NC 4.0). 32 bearings x 4 operating conditions x 20 recordings of ~4 s.
- Signals used: `vibration_1`, `phase_current_1` and `phase_current_2`.
  - They are stored at 64 kHz on one shared time axis, so they are sample-synchronous.
  - Both modalities are decimated to 16 kHz with the same anti-aliasing FIR filter.
  - The first and last 10 ms are trimmed. Windows are 0.256 s (4096 samples), non-overlapping,
    15 per recording.
- Labels come from the per-bearing fact sheets, not filenames. The 3-class task (healthy / outer ring /
  inner ring) uses 27 bearings (6 / 12 / 9).
- Five bearings are excluded as "combined" damage (both rings damaged): KB23, KB24, KB27, **KI04 and
  KI14**. The KI04 and KI14 fact sheets list a secondary outer-ring indentation, which the "KI"
  prefix does not reveal.
- Data defects are listed rather than imputed:
  - 1 unreadable file (KA08, defective in the published archive);
  - 56 recordings in the 3-class task whose timestamp-derived rate deviates by more than 3 % from
    64 kHz.
  - 2103 recordings / 31,545 windows remain (healthy 7,155, OR 13,920, IR 10,470).

## 3. Protocols and leakage controls
- **A — unseen bearings, represented conditions:** 6 outer folds over bearings, stratified by class
  and damage origin; each bearing is tested exactly once (4-5 test bearings per fold).
- **B — unseen bearings and an unseen condition:** same folds; train/val use 1500-rpm conditions only;
  test = held-out bearings at N09_M07_F10 (900 rpm).
- **C — simulated disturbances** on protocol-A test windows (29 scenarios). Protocol B uses only
  clean / vibration missing / current missing.
- **Validation:** inner validation per fold uses 1 healthy + 2 OR + 2 IR bearings, disjoint from
  train and test.
- **Asserted in code:**
  - no bearing or recording overlap between train, validation and test;
  - every class present in train and validation;
  - the held-out condition absent from protocol B's train and validation sets;
  - windows never cross recordings.
- **Fitted on training windows only:** standardizer, quality thresholds, RF models and their
  imputation means.
- **Fitted on validation only:** early stopping, RF grid choice, routes, temperatures, thresholds and
  the conflict switch. Nothing is selected on test.
- **Uncertainty unit:** the held-out bearing, because windows are correlated. Reported as:
  - per-bearing accuracy;
  - bearing-balanced recall with a within-class cluster bootstrap;
  - between-fold SD, with seeds averaged within each fold;
  - seed SD;
  - paired per-bearing comparisons.

## 4. Models, training, calibration, policy
- **RF baselines:** random forests on 14 documented features per channel (vibration / current /
  combined), grid-searched (4 points) on validation.
- **CNNs** (Adam 1e-3, at most 25 epochs, patience 5):
  - CNN vibration (65,635 parameters) and CNN current (66,659);
  - standard and sensor-masked fusion (132,163 each, identical architecture);
  - masked fusion trains with both sensors present / vibration masked / current masked at
    50 / 25 / 25 %.
- **Checkpoint selection differed between the two fusion models.**
  - Standard fusion: validation macro-F1 with both sensors present.
  - Masked fusion: mean validation macro-F1 over three states (both present, vibration only,
    current only).
  - The comparison therefore changes two things at once: training-time masking and the selection
    objective.
- **Policy:**
  1. quality flags → sensor state;
  2. route chosen per state by validation macro-F1;
  3. one temperature per route;
  4. per-state threshold that minimises the validation **decision cost**, subject to validation
     coverage ≥ 0.7.
- **Decision cost weights** (frozen in the config, assumed rather than measured):
  - correct accepted prediction 0;
  - wrong accepted prediction 1;
  - +1 extra if a true fault is accepted as healthy;
  - inspection 0.25.
- **Calibrated choices** (protocol A, 18 units):
  - both-sensors route: masked fusion in 11 units, standard fusion in 7;
  - vibration-only fallback: CNN vibration in 13, masked fusion in 5;
  - current-only fallback: CNN current in 14, masked fusion in 4;
  - the conflict rule was never enabled;
  - thresholds ranged from 0 to 0.7;
  - fitted temperatures ranged from 0.26 to the upper bound of 20.

## 5. Results (protocol A unless noted; system macro-F1, where an inspection request counts as not correct)

### 5.1 Clean held-out bearings
| model | macro-F1 | between-fold SD | fold-seed unit SD (orig. "fold SD") | bearing-balanced recall [95 % cluster bootstrap] | healthy false alarm | coverage | decision cost |
|---|---|---|---|---|---|---|---|
| RF combined | **0.693** | 0.254 | 0.232 | 0.685 [0.534, 0.821] | 0.304 | 1.00 | **0.347** |
| RF vibration / RF current | 0.587 / 0.564 | 0.315 / 0.210 | 0.288 / 0.192 | 0.580 / 0.556 | 0.370 / 0.521 | 1.00 | 0.481 / 0.490 |
| CNN vibration | 0.616 | 0.131 | 0.134 | 0.624 [0.490, 0.744] | 0.283 | 1.00 | 0.467 |
| CNN current | 0.474 | 0.181 | 0.194 | 0.473 [0.355, 0.596] | 0.629 | 1.00 | 0.661 |
| Standard fusion | 0.588 | 0.107 | 0.124 | 0.605 [0.469, 0.732] | 0.287 | 1.00 | 0.534 |
| Masked fusion | 0.627 | 0.132 | 0.135 | 0.648 [0.510, 0.767] | 0.220 | 1.00 | 0.485 |
| Routing, no abstention | 0.598 | 0.123 | 0.131 | 0.615 [0.482, 0.739] | 0.282 | 1.00 | 0.517 |
| Full system | 0.540 (accepted 0.604) | 0.188 | 0.184 | 0.504 [0.362, 0.642] | 0.184 | 0.81 | 0.462 |

- **Seed SD:** 0.02-0.05 for the CNNs. It reflects training randomness only, because every seed is
  tested on the same bearings.
- **Between-fold SD:** 0.11-0.32. It is computed with seeds averaged within each fold first, since
  seeds of one fold are not independent observations.
- **Original "fold SD":** 0.12-0.29. It pooled all 18 fold-seed units and has been renamed.
- Which bearings are held out matters far more than anything tuned. The confidence intervals of all
  models overlap widely.

### 5.2 Known sensor unavailability
| model | vibration missing | current missing |
|---|---|---|
| RF combined (train-mean imputation) | 0.377 | 0.445 |
| Standard fusion (zero-fill) | 0.386 | 0.585 |
| Masked fusion | 0.438 | **0.645** |
| Unimodal expert (CNN current / CNN vibration) | **0.474** | 0.616 |
| Routing, no abstention / full system | 0.473 / 0.451 | 0.610 / 0.571 |

- **Current missing:** masked fusion beat standard fusion by +0.057 mean per-bearing accuracy.
  15 of 27 bearings were better and 6 worse (exploratory Wilcoxon p = 0.026).
  - This original comparison mixes masking with the multi-state selection objective (§4). With
    matched selection (§8) the gain remains: +0.049 per bearing, 14 better / 7 worse, all 6 folds.
- **Vibration missing:** the gain was smaller and not consistent (+0.045; 13 bearings better,
  11 worse).
- **Fallback choice:** the current-only expert beat masked fusion when vibration was lost. The
  validated routing captured that only partly.

### 5.3 Simulated corruptions (not flagged → undetected degradation)
The quality layer flagged none of the noise scenarios down to 0 dB, and at −5 dB it flagged only 3 %
of vibration and 11 % of current windows.

| model | mean macro-F1 over 15 noise scenarios | relative to clean |
|---|---|---|
| RF combined | 0.492 | 0.71 |
| CNN vibration | 0.565 | 0.92 |
| Standard fusion | 0.484 | 0.82 |
| Masked fusion | 0.504 | 0.80 |
| Full system | 0.451 | 0.84 |

- **RF combined** is the most fragile to current noise: 0.693 → 0.499 already at 20 dB SNR.
- **Masked vs. standard fusion:**
  - better for current noise (0 dB: +0.058 per bearing; 14 bearings better, 9 worse);
  - worse for strong vibration noise (0 dB: −0.066 macro-F1 over fold-seed units; 5 of 18 units
    better).

### 5.4 Observable failures: where the quality gate helps and where it hurts
- **Flatline** is caught 100 % of the time, and gating helps:
  - vibration flatline: 0.341 → 0.438;
  - current flatline: 0.408 → 0.645 (+0.197 per bearing; 20 bearings better, 7 worse; p = 0.008).
- **25 % dropout and clipping** are also flagged (79-100 %), but the gate *hurts*:
  - vibration dropout: 0.600 → 0.438;
  - vibration clipped at 50 %: 0.634 → 0.484 (0 of 18 fold-seed units improved).
- The flags are binary. A "degraded but still informative" state would need a different rule.

### 5.5 Abstention: a measured trade-off, not a free gain
This compares routing without abstention with the full system (same routes; only the threshold
differs) on clean test data. Decision cost uses the frozen weights of §4; lower is better.

| protocol | system | system macro-F1 | accepted macro-F1 | coverage | inspection rate | healthy false alarm | faults accepted as healthy | decision cost |
|---|---|---|---|---|---|---|---|---|
| A | routing, no abstention | 0.598 | 0.598 | 1.000 | 0.000 | 0.282 | 0.139 | 0.5165 |
| A | full system | 0.540 | 0.604 | 0.811 | 0.189 | 0.184 | 0.111 | **0.4617** |
| B | routing, no abstention | 0.359 | 0.359 | 1.000 | 0.000 | 0.294 | 0.426 | 0.9406 |
| B | full system | 0.335 | 0.369 | 0.823 | 0.177 | 0.214 | 0.376 | **0.8310** |

These costs match the independent audit's recomputation exactly
(`artifacts/independent_audit/evidence.json`).

**Trade-off in one line (clean, protocol A / B):** coverage 1.00 → 0.81 / 0.82; system macro-F1
0.598 → 0.540 / 0.359 → 0.335; accepted macro-F1 0.598 → 0.604 / 0.359 → 0.369; assumed decision cost
0.517 → 0.462 / 0.941 → 0.831. The cost improvement depends entirely on the assumed weights (§4).

**What it buys and what it costs:**
- Abstention replaces 17.7 % (protocol B) to 18.9 % (protocol A) of predictions with inspection
  requests.
- That lowers system macro-F1 by 0.024 (protocol B) to 0.058 (protocol A).
- It raises accepted macro-F1 slightly (+0.006 / +0.010).
- It lowers false alarms and faults accepted as healthy.
- Net effect: it lowers the configured decision cost.

**Consistency across scenarios and units:**
- Across protocol A's 29 scenarios, the full system's cost is:
  - lower in 26;
  - equal in 3 (both sensors lost, where every window is inspected anyway);
  - never higher.
- Clean, per (fold, seed) unit, the cost is lower / equal / higher in:
  - protocol A: 13 / 4 / 1 of 18 units;
  - protocol B: 12 / 5 / 1 of 18 units.

**Why this does not show useful uncertainty:**
- **Random-abstention reference.** This is arithmetic on the saved counts: abstaining on the same
  fraction of windows *independently of correctness* would cost:

  | scenario | random-abstention reference | observed full system |
  |---|---|---|
  | A clean | 0.466 | 0.462 |
  | A vibration missing | 0.598 | 0.583 |
  | A current missing | 0.447 | 0.425 |
  | B clean | 0.817 | 0.831 |

  - On protocol A, almost all of the cost gain is what random abstention would give.
  - On protocol B the confidence-based abstention is *worse* than random.
  - This agrees with the flat coverage curve: accepted error is 0.409 at full coverage and 0.405 at
    62 % (threshold swept post hoc, for illustration only).
- **Inspecting everything is cheaper.** Under these weights, inspecting every window costs 0.25.
  That is lower than every model and the full system on every clean test set; the best model is
  RF combined at 0.347 on protocol A. Only the validation coverage constraint (≥ 0.7) stops the
  policy from inspecting everything. A lower decision cost therefore mostly reflects the assumed
  price of inspection relative to an error, given error rates of about 0.3-0.4.
- **A simpler model is cheaper still.** The RF on combined features, without any abstention, has a
  lower clean protocol-A cost (0.347) than the full system (0.462).

**Conclusion:** on these clean test sets, abstention reduces diagnostic coverage and system
macro-F1 while improving the configured cost. This does not establish trustworthy uncertainty or
industrial usefulness. The cost weights are assumptions, and the confidence score barely beats
random selection on unseen bearings.

### 5.6 Condition shift (protocol B vs. the same bearings and condition in protocol A)
| model | condition seen (A) | condition held out (B) |
|---|---|---|
| RF combined | 0.710 | 0.529 |
| CNN vibration | 0.585 | 0.438 |
| Masked fusion | 0.571 | 0.391 |
| Full system | 0.473 | 0.335 |

- **Inner-ring recall** nearly vanishes for the networks (masked fusion 0.11).
- **False quality flags:** the RMS plausibility check flags 2.5 % of clean 900-rpm vibration windows,
  because their amplitude lies outside the 1500-rpm training range.
- **Masking under condition shift:** masked fusion is not reliably better than standard fusion
  (+0.038 clean, −0.049 with current missing).

### 5.7 Failure cases
- **K002 (healthy):** misdiagnosed by every model in protocol A (accuracy ≤ 0.02).
- **KA03:** ≤ 0.09 for every model except CNN current (0.23).
- **KA15:** 0.00 for all vibration-using networks (RF combined 0.77).
- **KA22:** ≤ 0.05 for CNN vibration and standard fusion (masked fusion 0.36, RF 0.88).
- **KI03 and KI21:** 0.00 for the RF, while the CNNs get KI21 right.
- **Real vs. artificial damage:** real (lifetime-test) damage is harder for every model.
  - Masked fusion: 0.525 on real vs. 0.605 on artificial bearings.
  - RF combined: 0.604 vs. 0.725.
- These bearing-specific failures dominate the between-fold spread.

### 5.8 Resources (CPU only)
Historical measurement: `artifacts/runs/full/benchmark.json` (old raw-window path, kept unchanged).
Re-measurement on the corrected inference path: `artifacts/benchmark_corrected/` (two runs, README there).
Both measure the original study's bundle (`configs/full.yaml`, protocol A, fold 0, seed 0); Intel i7-1260P,
1 torch thread, batch 1, 50 warm-up and 500 timed iterations.

| component | parameters | state_dict size | median latency, historical (old path, uncontended) | median observed latency under contention, corrected path (2 runs) |
|---|---|---|---|---|
| CNN vibration | 65,635 | 273 kB | 0.53 ms | 1.39 / 1.44 ms |
| CNN current | 66,659 | 277 kB | 0.67 ms | 1.95 / 1.56 ms |
| Standard / masked fusion | 132,163 each | 548 kB each | 1.19 / 1.29 ms | 3.11-3.23 / 3.41-3.83 ms |
| Deployed bundle, end to end (both sensors) | — | — | 2.57 ms (p95 5.24) | 8.57 / 7.27 ms (p95 12.2 / 12.6) |
| Deployed bundle, vibration only | — | — | 1.70 ms | 5.09 / 4.63 ms |

- The two corrected-path measurements above took 17,664 raw samples per channel at 64 kHz (one window
  after decimation and the 10 ms edge trims); the old path took 16,448 with no trim. A subsequent
  boundary-length correction makes the exact minimum 17,661 samples, using the polyphase filter's
  ceiling output length. The historical measurements above are unchanged.
- **The re-measurement is not clean.** An unrelated CPU-heavy process from another project ran
  throughout and was not stopped. Model forward passes, whose code did not change, were 2.4-2.9x slower
  than historically, so the corrected-path latencies are observed latencies under that contention, not a
  clean or worst-case figure. The end-to-end /
  model ratio (2.1-2.2 vs 2.0 historically) suggests the corrected pre-processing adds little relative
  cost, but this was not isolated.
- **No clean corrected-path benchmark is available.** An idle-gated run
  (`scripts/benchmark_when_idle.py`; criterion fixed in advance: whole-machine CPU < 10 % and no other
  process ≥ 25 % of one core for 3 consecutive 30 s windows) waited from about 16:20 to 19:32 and a
  final bounded attempt waited about 2 minutes. The criterion was never met (0 of 370 windows idle): the
  other project's process used 75-100 % of one core in every window (`artifacts/benchmark_corrected/idle_wait.log`,
  `artifacts/benchmark_corrected/idle_attempt_final.log`). No measurement was taken and the criterion was not relaxed. The clean
  corrected-path latency is therefore **pending**; the historical figures above (old path) remain the
  only uncontended latencies.
- The benchmark code now records, in each result, the CPU load sampled during the measurement and the
  route the policy actually executed for the timed input. The two contended runs predate that change.
- After the final code-review fixes, an integration measurement was saved separately to
  `artifacts/final_fixes/benchmark_observed.json`. It records the executed routes and process load
  using the refreshed sampler. It ran alongside verification work, without an idle gate, and is
  another observed measurement under contention; it does not replace the historical figures or
  satisfy the pending clean-benchmark requirement.
- Bundle files (1.11 MB) and process RSS after loading (312-316 MiB) match the historical values.
- No real-time or embedded target was specified, so no suitability claim is made.

## 6. Does the evidence support the hypothesis?
- **Sensor-masked learning: weakly supported, and confounded.** Masked fusion beat standard fusion
  with the same architecture and training budget:
  - clean 0.627 vs 0.588 (12 of 18 fold-seed units better);
  - current missing 0.645 vs 0.585;
  - most simulated corruptions.

  Caveats:
  - The two models also differed in their checkpoint-selection objective (§4). The follow-up
    matched ablation (§8) removed that difference: the advantage largely remained on clean and
    current-missing inputs and became inconclusive on vibration-missing inputs. It is post hoc
    and rests on 6 folds.
  - Per-bearing effects are small relative to the bearing-to-bearing spread (between-fold SD
    0.11-0.13 for the fusion models). Most are not significant even before correcting for multiple
    comparisons.
- **Validation-calibrated fallback policy: not supported as evidence of reliable fallback or
  uncertainty.**
  - Routing helped only for dead (flatline) sensors.
  - The binary quality gate hurt for partially informative signals.
  - Abstention did lower the assumed decision cost (A 0.517 → 0.462; B 0.941 → 0.831), at the price
    of coverage and system macro-F1. On protocol A, almost all of that gain is what random
    abstention at the same coverage would give; on protocol B it is worse than random.
  - All calibration rests on validation sets of only 5 bearings per fold.
- **Absolute level:** the best clean model was a random forest on hand-crafted combined features
  (0.693 macro-F1; lowest clean decision cost, 0.347). Its robustness to current noise was poor, so
  no single model dominated across conditions.

## 7. Limitations
- **Small sample:** 27 bearings, only 6 of them healthy. Bearing-level confidence intervals are wide,
  and the calibration sets are tiny.
- **Narrow setting:** laboratory test rig, one bearing type, four conditions, artificial and
  accelerated-lifetime damage.
- **Simulated disturbances:** applied to decimated windows. Real sensor faults (cable, mounting,
  EMI, aliasing) are not represented.
- **Assumed costs:** the decision-cost weights (inspection 0.25, error 1, +1 for a missed fault) are
  assumptions. Under them, inspecting everything is cheaper than any evaluated model.
- **Masking comparison:** in the original study masking and the checkpoint-selection objective
  differ together (§4). The matched ablation (§8) addresses the selection objective only for the
  all-states rule, only on protocol A and three scenarios, and was run after the test results were
  seen. The clean-only matched variant was not run.
- **Hyperparameters:** one fixed a-priori set for the networks; only early stopping is tuned.
- **Timing anomalies:** the nominal 64 kHz rate is assumed; 56 recordings are excluded under the
  3 % timestamp-rate rule.
- **Protocol B:** holds out one condition (900 rpm), not every condition in turn.
- **Folds:** six grouped folds rather than leave-one-bearing-out.
- **Run history:** runs were restarted with different torch thread counts because of CPU contention
  from an unrelated process (`docs/reproducibility.md`).
- **Latency:** the only corrected-path latencies are observed latencies under contention from an
  unrelated process; a clean corrected-path benchmark is pending (§5.8).
- **Inference fixes:** the input-contract fixes (§0) change the raw-recording window grid (10 ms edge
  trim, matching training). The saved study outputs came from the cached, already trimmed windows
  and are unaffected.

## 8. Follow-up: matched checkpoint-selection ablation (run; exploratory)
**Status and scope.** Designed and run after the original test results had been examined, so it is a
follow-up exploratory experiment, not a confirmatory test. The config was frozen before running
(`artifacts/ablation_matched_selection_freeze/`); nothing was tuned on test outcomes.
- **Config:** `configs/ablation_matched_selection.yaml`. Both fusion models keep the epoch with the best
  mean validation macro-F1 over both-present / vibration-only / current-only. Same splits (fingerprint
  `217276c1e8ba867a`), seeds and training budget as the study. Protocol A; clean and SIMULATED
  vibration-missing / current-missing inputs.
- **Completed:** 18 / 18 fold-seed units, about 1 h 16 min wall time with 7 threads.
  - Only standard fusion was retrained.
  - CNN, masked-fusion and RF checkpoints were copied; they stayed SHA-256 identical to the study's
    files before and after the run, and re-evaluating masked fusion reproduced the study's counts
    exactly.
  - All 18 retrained models recorded the three-state objective.
  - In 14 / 18 units the retraining followed a bitwise-identical trajectory to the original, so only
    the chosen epoch changed (it changed in 7 / 18 units). The other 4 units differ slightly,
    consistent with the documented thread-count change.

| scenario | standard fusion, original selection | standard fusion, matched selection | masked fusion |
|---|---|---|---|
| clean: macro-F1 (between-fold SD) | 0.588 (0.107) | 0.593 (0.108) | 0.627 (0.132) |
| clean: fault recall | 0.850 | 0.855 | 0.865 |
| vibration missing: macro-F1 (SD) | 0.386 (0.148) | 0.398 (0.148) | 0.438 (0.055) |
| vibration missing: fault recall | 0.758 | 0.801 | 0.760 |
| current missing: macro-F1 (SD) | 0.585 (0.145) | 0.591 (0.154) | 0.645 (0.175) |
| current missing: fault recall | 0.868 | 0.863 | 0.890 |

Masked minus standard fusion (per-bearing accuracy averaged over seeds, 27 bearings; Wilcoxon p
exploratory and uncorrected; per-fold = seeds averaged within each fold):

| scenario | selection | pooled macro-F1 diff | mean bearing diff | bearings better / worse | Wilcoxon p | mean fold diff (between-fold SD) | folds masked better |
|---|---|---|---|---|---|---|---|
| clean | original | +0.039 | +0.038 | 13 / 10 | 0.25 | +0.027 (0.034) | 6 / 6 |
| clean | matched | +0.035 | +0.033 | 13 / 9 | 0.33 | +0.029 (0.028) | 6 / 6 |
| vibration missing | original | +0.052 | +0.045 | 13 / 11 | 0.35 | +0.017 (0.118) | 5 / 6 |
| vibration missing | matched | +0.041 | +0.033 | 13 / 11 | 0.53 | +0.007 (0.113) | 5 / 6 |
| current missing | original | +0.060 | +0.057 | 15 / 6 | 0.026 | +0.043 (0.053) | 5 / 6 |
| current missing | matched | +0.054 | +0.049 | 14 / 7 | 0.039 | +0.043 (0.023) | 6 / 6 |

**Interpretation.**
- Matching the selection objective changed standard fusion very little (+0.005 to +0.012 macro-F1).
  The selection difference therefore explains only a small part (roughly 10-20 %) of the original gap.
- **Clean and current missing:** most of the masked-fusion advantage remains (+0.035 and +0.054
  pooled macro-F1), and every fold favours masked fusion. Per bearing it is mixed on clean
  (13 vs 9 bearings) and more consistent with current missing (14 vs 7).
- **Vibration missing:** inconclusive. The pooled macro-F1 gain (+0.041) comes with *lower* fault
  recall (−0.041), a fold-mean difference of +0.007 with between-fold SD 0.113, and a balanced
  bearing split.
- **Strength of evidence:** this is modest support that training-time masking, rather than the
  selection objective, drives the gain on clean and current-missing inputs. Effects are of the same
  order as the between-fold SD of each model (0.11-0.18). The design has 6 folds and 27 bearings,
  the p-values are uncorrected, and the analysis is post hoc.
- **Not covered:** the clean-only matched variant, protocol B and the corruption scenarios.
- Tables: `reports/ablation_matched_selection/ablation_comparison.md`. Commands and provenance:
  `reports/ablation_matched_selection/README.md`.

Optional future experiments (none of these was run):
- the clean corrected-path latency benchmark on an idle machine (a measurement, not training);
- the clean-only matched-selection variant (`configs/ablation_matched_selection_clean_only.yaml`);
- leave-one-bearing-out evaluation, and protocol B with every condition held out in turn;
- graded quality scores;
- bearing-grouped conformal abstention, compared against a random-abstention reference;
- a sensitivity analysis of the cost weights;
- the optional binary task.

## 9. Résumé description (measured work only)
Built a reproducible PyTorch/scikit-learn pipeline for vibration + motor-current bearing-fault
diagnosis on the Paderborn dataset (27 bearings, 31.5k windows). It has fact-sheet-verified labels,
bearing-grouped leakage-checked evaluation, and a seeded simulated-sensor-failure benchmark
(29 scenarios). Findings:
- Sensor-masked fusion modestly outperformed standard fusion: clean macro-F1 0.627 vs 0.588,
  current-sensor loss 0.645 vs 0.585, over 6 folds x 3 seeds. A follow-up ablation with matched
  checkpoint selection kept most of the gain (+0.035 clean, +0.054 current loss; exploratory).
- A validation-calibrated abstention policy traded coverage and macro-F1 for a lower assumed
  decision cost (coverage 0.81, system macro-F1 0.598 → 0.540, cost 0.517 → 0.462 on protocol A).
  Its confidence barely beat random selection on unseen bearings, a documented negative result.
- A random forest on hand-crafted combined features was the best clean model (macro-F1 0.693) but
  the most fragile to current-sensor noise.
