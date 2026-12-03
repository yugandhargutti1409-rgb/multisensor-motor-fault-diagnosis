# Generated results: `ablation_matched_selection`

**Data: Paderborn real data.** Generated from saved evaluation outputs in `artifacts/runs/ablation_matched_selection`. Inspection requests are never counted as correct diagnoses.

Metric definitions (see `src/motor_fault/evaluation/metrics.py`): macro-F1 and accepted macro-F1 average over all 3 task classes (a class with no correct accepted prediction contributes 0; accepted macro-F1 is undefined, `n/a`, when nothing is accepted). Between-fold SD: sample SD across outer folds after averaging the seeds of each fold. Fold-seed unit SD: SD over all (fold, seed) units, which treats seeds that share test bearings as if independent (shown for comparison only). Seed SD: SD across seeds of the pooled metric (same test bearings, so it reflects training randomness only).

Decision cost = mean per-window cost with the frozen policy weights: inspection 0.25, wrong accepted prediction 1, plus 1 when a true fault is accepted as healthy; a correct accepted prediction costs 0. Lower is better. These weights are ASSUMED (set a priori in the config and used to calibrate the policy on validation data); they are not empirically established industrial costs.

## Protocol A

### Clean held-out bearings

| model | macro-F1 (pooled) | between-fold SD | fold-seed unit SD | seed SD | bearing-balanced recall [95% cluster-bootstrap] | aggregate fault recall | healthy false-alarm | coverage | accepted macro-F1 | decision cost | correct / wrong / inspect |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RF vib | 0.587 | 0.315 | 0.288 | 0 (deterministic RF) | 0.580 [0.431, 0.718] | 0.926 | 0.370 | 1.000 | 0.587 | 0.4812 | 18183 / 13362 / 0 |
| RF cur | 0.564 | 0.210 | 0.192 | 0 (deterministic RF) | 0.556 [0.410, 0.705] | 0.919 | 0.521 | 1.000 | 0.564 | 0.4898 | 18070 / 13475 / 0 |
| RF combined | 0.693 | 0.254 | 0.232 | 0 (deterministic RF) | 0.685 [0.534, 0.821] | 0.968 | 0.304 | 1.000 | 0.693 | 0.3465 | 21388 / 10157 / 0 |
| CNN vib | 0.616 | 0.131 | 0.134 | 0.021 | 0.624 [0.490, 0.744] | 0.913 | 0.283 | 1.000 | 0.616 | 0.4671 | 18936 / 12609 / 0 |
| CNN cur | 0.474 | 0.181 | 0.194 | 0.045 | 0.473 [0.355, 0.596] | 0.795 | 0.629 | 1.000 | 0.474 | 0.6606 | 15694 / 15851 / 0 |
| Std fusion | 0.593 | 0.108 | 0.121 | 0.018 | 0.608 [0.469, 0.743] | 0.855 | 0.276 | 1.000 | 0.593 | 0.5262 | 18482 / 13063 / 0 |
| Masked fusion | 0.627 | 0.132 | 0.135 | 0.039 | 0.648 [0.510, 0.767] | 0.865 | 0.220 | 1.000 | 0.627 | 0.4853 | 19534 / 12011 / 0 |
| Std fusion + quality gate | 0.593 | 0.108 | 0.121 | 0.018 | 0.608 [0.469, 0.743] | 0.855 | 0.276 | 1.000 | 0.593 | 0.5262 | 18483 / 13062 / 0 |
| Masked fusion + quality gate | 0.627 | 0.132 | 0.135 | 0.039 | 0.648 [0.510, 0.767] | 0.865 | 0.220 | 1.000 | 0.627 | 0.4853 | 19535 / 12010 / 0 |
| Unimodal experts + quality gate | 0.593 | 0.108 | 0.121 | 0.018 | 0.608 [0.469, 0.743] | 0.855 | 0.276 | 1.000 | 0.593 | 0.5262 | 18482 / 13063 / 0 |
| Routing (no abstention) | 0.615 | 0.138 | 0.140 | 0.026 | 0.633 [0.498, 0.754] | 0.869 | 0.258 | 1.000 | 0.615 | 0.4944 | 19133 / 12412 / 0 |
| Full system (routing + abstention) | 0.557 | 0.193 | 0.185 | 0.011 | 0.520 [0.386, 0.651] | 0.716 | 0.181 | 0.807 | 0.627 | 0.4354 | 15619 / 9827 / 6099 |

Per-class recall (clean):

| model | healthy | outer_ring | inner_ring |
|---|---|---|---|
| RF vib | 0.630 | 0.594 | 0.517 |
| RF cur | 0.479 | 0.633 | 0.557 |
| RF combined | 0.696 | 0.630 | 0.730 |
| CNN vib | 0.717 | 0.482 | 0.678 |
| CNN cur | 0.371 | 0.589 | 0.463 |
| Std fusion | 0.724 | 0.502 | 0.603 |
| Masked fusion | 0.780 | 0.502 | 0.666 |
| Std fusion + quality gate | 0.724 | 0.502 | 0.603 |
| Masked fusion + quality gate | 0.780 | 0.502 | 0.666 |
| Unimodal experts + quality gate | 0.724 | 0.502 | 0.603 |
| Routing (no abstention) | 0.742 | 0.478 | 0.685 |
| Full system (routing + abstention) | 0.603 | 0.363 | 0.597 |

### Scenario table (system macro-F1; coverage in parentheses for the full system)

| scenario | RF combined | CNN vib | CNN cur | Std fusion | Masked fusion | Masked fusion + quality gate | Unimodal experts + quality gate | Routing (no abstention) | Full system (routing + abstention) |
|---|---|---|---|---|---|---|---|---|---|
| clean | 0.693 | 0.616 | 0.474 | 0.593 | 0.627 | 0.627 | 0.593 | 0.615 | 0.557 (0.81) |
| vib_missing | 0.377 | 0.000 | 0.474 | 0.398 | 0.438 | 0.438 | 0.474 | 0.473 | 0.451 (0.86) |
| cur_missing | 0.445 | 0.616 | 0.000 | 0.591 | 0.645 | 0.645 | 0.616 | 0.610 | 0.571 (0.84) |

### Full system outcome breakdown by scenario

| scenario | correct | wrong | inspect | fault recall | faults inspected | faults accepted as healthy | healthy false alarm | healthy inspected | accepted macro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| clean | 15619 | 9827 | 6099 | 0.716 | 0.187 | 0.098 | 0.181 | 0.217 | 0.627 |
| vib_missing | 13803 | 13247 | 4494 | 0.713 | 0.122 | 0.165 | 0.436 | 0.212 | 0.489 |
| cur_missing | 16163 | 10379 | 5003 | 0.764 | 0.163 | 0.073 | 0.228 | 0.144 | 0.624 |

### Abstention trade-off: routing without abstention vs full system (decision cost: lower is better)

| scenario | system | system macro-F1 | accepted macro-F1 | coverage | inspection rate | healthy false alarm | faults accepted as healthy | decision cost |
|---|---|---|---|---|---|---|---|---|
| clean | Routing (no abstention) | 0.615 | 0.615 | 1.000 | 0.000 | 0.258 | 0.131 | 0.4944 |
| clean | Full system (routing + abstention) | 0.557 | 0.627 | 0.807 | 0.193 | 0.181 | 0.098 | 0.4354 |
| vib_missing | Routing (no abstention) | 0.473 | 0.473 | 1.000 | 0.000 | 0.617 | 0.193 | 0.6562 |
| vib_missing | Full system (routing + abstention) | 0.451 | 0.489 | 0.858 | 0.142 | 0.436 | 0.165 | 0.5835 |
| cur_missing | Routing (no abstention) | 0.610 | 0.610 | 1.000 | 0.000 | 0.272 | 0.103 | 0.4841 |
| cur_missing | Full system (routing + abstention) | 0.571 | 0.624 | 0.841 | 0.159 | 0.228 | 0.073 | 0.4248 |

Per (fold, seed) unit: decision cost of the full system minus routing without abstention (negative = abstention lowered the cost). Folds are the independent units; seeds share test bearings.

| scenario | units lower / equal / higher cost (of n) | mean difference | per-fold mean difference (seeds averaged) |
|---|---|---|---|
| clean | 13 / 4 / 1 (of 18) | -0.0607 | f0: -0.112, f1: -0.021, f2: -0.001, f3: -0.098, f4: -0.068, f5: -0.064 |
| vib_missing | 10 / 8 / 0 (of 18) | -0.0732 | f0: -0.113, f1: -0.036, f2: -0.057, f3: -0.105, f4: +0.000, f5: -0.128 |
| cur_missing | 13 / 4 / 1 (of 18) | -0.0600 | f0: -0.139, f1: -0.021, f2: -0.001, f3: -0.111, f4: -0.055, f5: -0.034 |

Reference (arithmetic on the saved counts, not an experiment): expected cost if the same fraction of windows were sent to inspection independently of correctness, = coverage x cost(no abstention) + (1 - coverage) x 0.25. A full-system cost close to this reference means the cost gain comes from replacing average-cost windows by 0.25-cost inspections, not from the confidence ranking errors. For comparison, inspecting every window costs 0.25.

| scenario | full system cost | random-abstention reference |
|---|---|---|
| clean | 0.4354 | 0.4493 |
| cur_missing | 0.4248 | 0.4466 |
| vib_missing | 0.5835 | 0.5976 |

## Per-fold clean macro-F1, protocol A (mean over seeds [min, max])

| model | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|---|
| RF combined | 0.87 [0.87, 0.87] | 0.87 [0.87, 0.87] | 0.73 [0.73, 0.73] | 0.40 [0.40, 0.40] | 0.67 [0.67, 0.67] | 0.26 [0.26, 0.26] |
| CNN vib | 0.67 [0.54, 0.74] | 0.74 [0.73, 0.76] | 0.64 [0.55, 0.68] | 0.52 [0.41, 0.59] | 0.54 [0.50, 0.64] | 0.37 [0.36, 0.38] |
| CNN cur | 0.48 [0.27, 0.73] | 0.38 [0.22, 0.47] | 0.23 [0.15, 0.32] | 0.53 [0.49, 0.59] | 0.74 [0.63, 0.82] | 0.33 [0.29, 0.35] |
| Std fusion | 0.66 [0.57, 0.80] | 0.65 [0.50, 0.76] | 0.61 [0.58, 0.62] | 0.51 [0.43, 0.60] | 0.56 [0.51, 0.63] | 0.37 [0.35, 0.39] |
| Masked fusion | 0.73 [0.57, 0.84] | 0.70 [0.65, 0.77] | 0.65 [0.60, 0.70] | 0.52 [0.50, 0.54] | 0.56 [0.47, 0.64] | 0.38 [0.35, 0.39] |
| Routing (no abstention) | 0.75 [0.62, 0.84] | 0.70 [0.65, 0.76] | 0.62 [0.60, 0.64] | 0.51 [0.43, 0.60] | 0.56 [0.47, 0.64] | 0.36 [0.35, 0.39] |
| Full system (routing + abstention) | 0.71 [0.60, 0.81] | 0.66 [0.65, 0.68] | 0.62 [0.60, 0.64] | 0.24 [0.14, 0.35] | 0.50 [0.42, 0.59] | 0.32 [0.30, 0.35] |

## Per held-out bearing, clean, protocol A (correct-diagnosis rate, mean over seeds)

| bearing | class | RF combined | CNN vib | CNN cur | Std fusion | Masked fusion | Routing (no abstention) | Full system (routing + abstention) |
|---|---|---|---|---|---|---|---|---|
| K001 | healthy | 0.92 | 0.98 | 0.77 | 0.96 | 0.80 | 0.80 | 0.68 |
| K002 | healthy | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 |
| K003 | healthy | 1.00 | 0.78 | 0.31 | 0.51 | 0.87 | 0.75 | 0.64 |
| K004 | healthy | 0.73 | 0.68 | 0.82 | 1.00 | 0.99 | 0.99 | 0.99 |
| K005 | healthy | 0.52 | 0.84 | 0.10 | 0.86 | 1.00 | 0.89 | 0.30 |
| K006 | healthy | 1.00 | 1.00 | 0.19 | 1.00 | 1.00 | 1.00 | 1.00 |
| KA01 | outer_ring | 0.67 | 0.15 | 0.85 | 0.18 | 0.31 | 0.31 | 0.24 |
| KA03 | outer_ring | 0.00 | 0.06 | 0.23 | 0.16 | 0.00 | 0.00 | 0.00 |
| KA04 | outer_ring | 0.30 | 0.33 | 0.00 | 0.47 | 0.17 | 0.22 | 0.08 |
| KA05 | outer_ring | 0.35 | 0.73 | 0.76 | 0.81 | 0.78 | 0.86 | 0.33 |
| KA06 | outer_ring | 1.00 | 0.90 | 1.00 | 0.89 | 0.92 | 0.84 | 0.63 |
| KA07 | outer_ring | 1.00 | 0.76 | 0.05 | 0.32 | 0.55 | 0.40 | 0.24 |
| KA08 | outer_ring | 1.00 | 1.00 | 0.66 | 0.99 | 0.93 | 0.94 | 0.94 |
| KA09 | outer_ring | 0.91 | 0.77 | 0.67 | 0.89 | 0.95 | 0.90 | 0.81 |
| KA15 | outer_ring | 0.77 | 0.00 | 0.46 | 0.00 | 0.00 | 0.00 | 0.00 |
| KA16 | outer_ring | 0.65 | 0.91 | 0.99 | 0.89 | 0.78 | 0.83 | 0.83 |
| KA22 | outer_ring | 0.88 | 0.02 | 0.92 | 0.13 | 0.36 | 0.15 | 0.07 |
| KA30 | outer_ring | 0.01 | 0.13 | 0.45 | 0.25 | 0.23 | 0.23 | 0.15 |
| KI01 | inner_ring | 0.89 | 0.30 | 0.03 | 0.02 | 0.44 | 0.24 | 0.24 |
| KI03 | inner_ring | 0.00 | 0.37 | 0.81 | 0.22 | 0.09 | 0.16 | 0.03 |
| KI05 | inner_ring | 1.00 | 0.96 | 0.68 | 0.92 | 0.95 | 0.97 | 0.96 |
| KI07 | inner_ring | 0.91 | 0.39 | 0.58 | 0.41 | 0.51 | 0.63 | 0.38 |
| KI08 | inner_ring | 0.96 | 0.92 | 0.90 | 0.81 | 0.83 | 0.83 | 0.69 |
| KI16 | inner_ring | 0.95 | 0.77 | 0.00 | 0.85 | 0.88 | 0.89 | 0.88 |
| KI17 | inner_ring | 0.99 | 0.54 | 0.50 | 0.53 | 0.62 | 0.64 | 0.61 |
| KI18 | inner_ring | 0.89 | 0.85 | 0.30 | 0.69 | 0.68 | 0.81 | 0.69 |
| KI21 | inner_ring | 0.00 | 1.00 | 0.40 | 1.00 | 1.00 | 1.00 | 0.91 |

## Healthy false-alarm rate by operating condition (clean; denominator = all healthy windows of that condition)

Protocol A: false-alarm rate (macro-F1 in parentheses)

| condition | RF combined | CNN vib | CNN cur | Std fusion | Masked fusion | Routing (no abstention) | Full system (routing + abstention) |
|---|---|---|---|---|---|---|---|
| N09_M07_F10 | 0.205 (0.71) | 0.222 (0.59) | 0.661 (0.47) | 0.272 (0.60) | 0.196 (0.57) | 0.230 (0.59) | 0.106 (0.48) |
| N15_M01_F10 | 0.489 (0.66) | 0.359 (0.61) | 0.641 (0.53) | 0.275 (0.58) | 0.236 (0.65) | 0.267 (0.63) | 0.215 (0.58) |
| N15_M07_F04 | 0.169 (0.71) | 0.221 (0.65) | 0.560 (0.45) | 0.285 (0.58) | 0.188 (0.62) | 0.249 (0.60) | 0.187 (0.56) |
| N15_M07_F10 | 0.355 (0.69) | 0.331 (0.63) | 0.656 (0.42) | 0.271 (0.61) | 0.261 (0.66) | 0.285 (0.64) | 0.217 (0.60) |

## Paired comparisons (unit = held-out bearing; identical test windows)

d = per-bearing correct-diagnosis rate of A minus B (mean over seeds). Wilcoxon p is exploratory and uncorrected for the many comparisons. Fold-seed units: pooled macro-F1 difference per (fold, seed).

| protocol | comparison (A vs B) | scenario | mean d | median d | bearings A better / B better (of n) | Wilcoxon p | mean macro-F1 diff over fold-seed units | units A better |
|---|---|---|---|---|---|---|---|---|
| A | masked vs standard fusion (raw) | clean | +0.033 | +0.004 | 13 / 9 (of 27) | 0.325 | +0.029 | 11/18 |
| A | masked vs standard fusion (raw) | vib_missing | +0.033 | +0.001 | 13 / 11 (of 27) | 0.532 | +0.007 | 12/18 |
| A | masked vs standard fusion (raw) | cur_missing | +0.049 | +0.049 | 14 / 7 (of 27) | 0.039 | +0.043 | 10/18 |
| A | quality gate on masked fusion | clean | +0.000 | +0.000 | 0 / 0 (of 27) | n/a | +0.000 | 1/18 |
| A | quality gate on masked fusion | vib_missing | +0.000 | +0.000 | 0 / 0 (of 27) | n/a | +0.000 | 1/18 |
| A | quality gate on masked fusion | cur_missing | +0.000 | +0.000 | 0 / 0 (of 27) | n/a | +0.000 | 0/18 |
| A | validated routing vs masked fusion alone | clean | -0.013 | +0.000 | 10 / 7 (of 27) | 0.702 | -0.006 | 3/18 |
| A | validated routing vs masked fusion alone | vib_missing | +0.024 | +0.000 | 13 / 12 (of 27) | 0.874 | +0.082 | 7/18 |
| A | validated routing vs masked fusion alone | cur_missing | -0.037 | +0.000 | 11 / 12 (of 27) | 0.223 | -0.029 | 5/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | clean | -0.033 | -0.004 | 9 / 13 (of 27) | 0.325 | -0.029 | 7/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | vib_missing | +0.028 | +0.022 | 14 / 10 (of 27) | 0.874 | +0.084 | 9/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | cur_missing | -0.032 | +0.000 | 11 / 12 (of 27) | 0.367 | -0.023 | 8/18 |
| A | abstention (system macro-F1; inspection = not correct) | clean | -0.111 | -0.081 | 0 / 18 (of 27) | 0.000 | -0.074 | 0/18 |
| A | abstention (system macro-F1; inspection = not correct) | vib_missing | -0.056 | -0.029 | 0 / 16 (of 27) | 0.000 | -0.031 | 1/18 |
| A | abstention (system macro-F1; inspection = not correct) | cur_missing | -0.083 | -0.052 | 0 / 19 (of 27) | 0.000 | -0.052 | 0/18 |
| A | masked fusion vs RF combined features | clean | -0.061 | -0.073 | 8 / 16 (of 27) | 0.199 | -0.045 | 6/18 |
| A | masked fusion vs RF combined features | vib_missing | +0.002 | +0.000 | 13 / 12 (of 27) | 0.901 | +0.013 | 10/18 |
| A | masked fusion vs RF combined features | cur_missing | +0.187 | +0.030 | 14 / 10 (of 27) | 0.089 | +0.229 | 15/18 |
| A | full system vs RF combined features | clean | -0.184 | -0.204 | 5 / 19 (of 27) | 0.004 | -0.124 | 3/18 |
| A | full system vs RF combined features | vib_missing | -0.030 | -0.005 | 12 / 13 (of 27) | 0.750 | +0.065 | 14/18 |
| A | full system vs RF combined features | cur_missing | +0.067 | +0.007 | 12 / 10 (of 27) | 0.584 | +0.148 | 14/18 |

## Quality-layer flag rates on TEST windows (fraction of windows whose modality was flagged unusable)

| protocol | scenario | vibration flagged | current flagged |
|---|---|---|---|
| A | clean | 0.000 | 0.000 |
| A | vib_missing | 1.000 | 0.000 |
| A | cur_missing | 0.000 | 1.000 |

## Figures

![fig_clean_A.png](fig_clean_A.png)
![fig_missing_A.png](fig_missing_A.png)
![fig_false_alarm_condition_A.png](fig_false_alarm_condition_A.png)
![fig_per_bearing_A.png](fig_per_bearing_A.png)
![fig_confusion_A.png](fig_confusion_A.png)
![fig_coverage_A.png](fig_coverage_A.png)
![fig_ablation_A.png](fig_ablation_A.png)