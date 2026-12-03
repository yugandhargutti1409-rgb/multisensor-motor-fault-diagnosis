# Generated results: `full`

**Data: Paderborn real data.** Generated from saved evaluation outputs in `artifacts/runs/full`. Inspection requests are never counted as correct diagnoses.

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
| Std fusion | 0.588 | 0.107 | 0.124 | 0.033 | 0.605 [0.469, 0.732] | 0.850 | 0.287 | 1.000 | 0.588 | 0.5343 | 18350 / 13195 / 0 |
| Masked fusion | 0.627 | 0.132 | 0.135 | 0.039 | 0.648 [0.510, 0.767] | 0.865 | 0.220 | 1.000 | 0.627 | 0.4853 | 19534 / 12011 / 0 |
| Std fusion + quality gate | 0.588 | 0.107 | 0.124 | 0.033 | 0.605 [0.469, 0.732] | 0.850 | 0.287 | 1.000 | 0.588 | 0.5343 | 18351 / 13194 / 0 |
| Masked fusion + quality gate | 0.627 | 0.132 | 0.135 | 0.039 | 0.648 [0.510, 0.767] | 0.865 | 0.220 | 1.000 | 0.627 | 0.4853 | 19535 / 12010 / 0 |
| Unimodal experts + quality gate | 0.588 | 0.107 | 0.124 | 0.033 | 0.605 [0.469, 0.732] | 0.850 | 0.287 | 1.000 | 0.588 | 0.5343 | 18351 / 13194 / 0 |
| Routing (no abstention) | 0.598 | 0.123 | 0.131 | 0.029 | 0.615 [0.482, 0.739] | 0.861 | 0.282 | 1.000 | 0.598 | 0.5165 | 18642 / 12903 / 0 |
| Full system (routing + abstention) | 0.540 | 0.188 | 0.184 | 0.021 | 0.504 [0.362, 0.642] | 0.712 | 0.184 | 0.811 | 0.604 | 0.4617 | 15213 / 10358 / 5973 |

Per-class recall (clean):

| model | healthy | outer_ring | inner_ring |
|---|---|---|---|
| RF vib | 0.630 | 0.594 | 0.517 |
| RF cur | 0.479 | 0.633 | 0.557 |
| RF combined | 0.696 | 0.630 | 0.730 |
| CNN vib | 0.717 | 0.482 | 0.678 |
| CNN cur | 0.371 | 0.589 | 0.463 |
| Std fusion | 0.713 | 0.479 | 0.628 |
| Masked fusion | 0.780 | 0.502 | 0.666 |
| Std fusion + quality gate | 0.713 | 0.479 | 0.628 |
| Masked fusion + quality gate | 0.780 | 0.502 | 0.666 |
| Unimodal experts + quality gate | 0.713 | 0.479 | 0.628 |
| Routing (no abstention) | 0.718 | 0.478 | 0.655 |
| Full system (routing + abstention) | 0.585 | 0.373 | 0.557 |

### Scenario table (system macro-F1; coverage in parentheses for the full system)

| scenario | RF combined | CNN vib | CNN cur | Std fusion | Masked fusion | Masked fusion + quality gate | Unimodal experts + quality gate | Routing (no abstention) | Full system (routing + abstention) |
|---|---|---|---|---|---|---|---|---|---|
| clean | 0.693 | 0.616 | 0.474 | 0.588 | 0.627 | 0.627 | 0.588 | 0.598 | 0.540 (0.81) |
| vib_missing | 0.377 | 0.000 | 0.474 | 0.386 | 0.438 | 0.438 | 0.474 | 0.473 | 0.451 (0.86) |
| cur_missing | 0.445 | 0.616 | 0.000 | 0.585 | 0.645 | 0.645 | 0.616 | 0.610 | 0.571 (0.84) |
| both_missing | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (0.00) |
| noise_vib_snr20 | 0.693 | 0.614 | 0.474 | 0.588 | 0.626 | 0.626 | 0.588 | 0.598 | 0.539 (0.81) |
| noise_vib_snr10 | 0.695 | 0.595 | 0.474 | 0.584 | 0.610 | 0.610 | 0.584 | 0.590 | 0.532 (0.81) |
| noise_vib_snr5 | 0.666 | 0.562 | 0.474 | 0.558 | 0.552 | 0.552 | 0.558 | 0.551 | 0.504 (0.81) |
| noise_vib_snr0 | 0.475 | 0.506 | 0.474 | 0.524 | 0.466 | 0.466 | 0.524 | 0.510 | 0.457 (0.82) |
| noise_vib_snr-5 | 0.397 | 0.420 | 0.474 | 0.432 | 0.410 | 0.410 | 0.439 | 0.454 | 0.439 (0.88) |
| noise_cur_snr20 | 0.499 | 0.616 | 0.451 | 0.586 | 0.621 | 0.621 | 0.586 | 0.592 | 0.535 (0.81) |
| noise_cur_snr10 | 0.482 | 0.616 | 0.341 | 0.542 | 0.573 | 0.573 | 0.542 | 0.543 | 0.498 (0.83) |
| noise_cur_snr5 | 0.455 | 0.616 | 0.270 | 0.474 | 0.524 | 0.525 | 0.474 | 0.480 | 0.456 (0.85) |
| noise_cur_snr0 | 0.456 | 0.616 | 0.245 | 0.407 | 0.465 | 0.465 | 0.407 | 0.420 | 0.403 (0.88) |
| noise_cur_snr-5 | 0.463 | 0.616 | 0.237 | 0.365 | 0.410 | 0.419 | 0.366 | 0.382 | 0.373 (0.94) |
| noise_both_snr20 | 0.499 | 0.614 | 0.451 | 0.586 | 0.619 | 0.619 | 0.586 | 0.591 | 0.534 (0.81) |
| noise_both_snr10 | 0.464 | 0.595 | 0.342 | 0.533 | 0.550 | 0.550 | 0.533 | 0.526 | 0.482 (0.83) |
| noise_both_snr5 | 0.443 | 0.562 | 0.270 | 0.443 | 0.451 | 0.452 | 0.443 | 0.430 | 0.403 (0.84) |
| noise_both_snr0 | 0.349 | 0.506 | 0.244 | 0.338 | 0.357 | 0.357 | 0.338 | 0.341 | 0.313 (0.88) |
| noise_both_snr-5 | 0.343 | 0.419 | 0.236 | 0.295 | 0.326 | 0.327 | 0.294 | 0.314 | 0.296 (0.92) |
| flatline_vib | 0.395 | 0.310 | 0.474 | 0.311 | 0.341 | 0.438 | 0.474 | 0.473 | 0.451 (0.86) |
| flatline_cur | 0.436 | 0.616 | 0.306 | 0.422 | 0.408 | 0.645 | 0.616 | 0.610 | 0.571 (0.84) |
| flatline_both | 0.218 | 0.310 | 0.306 | 0.287 | 0.286 | 0.000 | 0.000 | 0.000 | 0.000 (0.00) |
| dropout_vib | 0.689 | 0.597 | 0.474 | 0.533 | 0.600 | 0.438 | 0.474 | 0.473 | 0.451 (0.86) |
| dropout_cur | 0.514 | 0.616 | 0.448 | 0.597 | 0.621 | 0.645 | 0.616 | 0.610 | 0.571 (0.84) |
| dropout_both | 0.515 | 0.598 | 0.448 | 0.555 | 0.599 | 0.000 | 0.000 | 0.000 | 0.000 (0.00) |
| clip_vib_0.5 | 0.657 | 0.622 | 0.474 | 0.582 | 0.634 | 0.484 | 0.517 | 0.518 | 0.489 (0.85) |
| clip_vib_0.2 | 0.581 | 0.557 | 0.474 | 0.538 | 0.570 | 0.438 | 0.474 | 0.473 | 0.451 (0.86) |
| clip_cur_0.5 | 0.572 | 0.616 | 0.293 | 0.567 | 0.624 | 0.645 | 0.616 | 0.610 | 0.571 (0.84) |
| clip_cur_0.2 | 0.449 | 0.616 | 0.247 | 0.583 | 0.625 | 0.645 | 0.616 | 0.610 | 0.571 (0.84) |

### Full system outcome breakdown by scenario

| scenario | correct | wrong | inspect | fault recall | faults inspected | faults accepted as healthy | healthy false alarm | healthy inspected | accepted macro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| clean | 15213 | 10358 | 5973 | 0.712 | 0.177 | 0.111 | 0.184 | 0.231 | 0.604 |
| vib_missing | 13803 | 13247 | 4494 | 0.713 | 0.122 | 0.165 | 0.436 | 0.212 | 0.489 |
| cur_missing | 16163 | 10379 | 5003 | 0.764 | 0.163 | 0.073 | 0.228 | 0.144 | 0.624 |
| both_missing | 0 | 0 | 31545 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | n/a |
| noise_vib_snr20 | 15184 | 10373 | 5988 | 0.710 | 0.178 | 0.112 | 0.183 | 0.229 | 0.604 |
| noise_vib_snr10 | 14963 | 10491 | 6092 | 0.688 | 0.190 | 0.122 | 0.174 | 0.202 | 0.595 |
| noise_vib_snr5 | 14290 | 11213 | 6042 | 0.637 | 0.206 | 0.158 | 0.164 | 0.144 | 0.558 |
| noise_vib_snr0 | 13411 | 12530 | 5604 | 0.557 | 0.187 | 0.256 | 0.063 | 0.145 | 0.501 |
| noise_vib_snr-5 | 13330 | 14307 | 3908 | 0.520 | 0.124 | 0.357 | 0.049 | 0.125 | 0.469 |
| noise_cur_snr20 | 15104 | 10567 | 5875 | 0.703 | 0.176 | 0.121 | 0.178 | 0.222 | 0.597 |
| noise_cur_snr10 | 14253 | 12043 | 5249 | 0.643 | 0.167 | 0.190 | 0.160 | 0.165 | 0.547 |
| noise_cur_snr5 | 13301 | 13562 | 4682 | 0.564 | 0.159 | 0.277 | 0.153 | 0.113 | 0.495 |
| noise_cur_snr0 | 12184 | 15724 | 3637 | 0.456 | 0.130 | 0.414 | 0.171 | 0.066 | 0.429 |
| noise_cur_snr-5 | 11716 | 17824 | 2005 | 0.410 | 0.070 | 0.521 | 0.187 | 0.043 | 0.385 |
| noise_both_snr20 | 15078 | 10575 | 5892 | 0.701 | 0.177 | 0.122 | 0.177 | 0.221 | 0.596 |
| noise_both_snr10 | 13803 | 12365 | 5377 | 0.611 | 0.180 | 0.209 | 0.156 | 0.140 | 0.528 |
| noise_both_snr5 | 11950 | 14506 | 5090 | 0.477 | 0.186 | 0.337 | 0.145 | 0.077 | 0.438 |
| noise_both_snr0 | 10147 | 17506 | 3892 | 0.340 | 0.116 | 0.544 | 0.035 | 0.147 | 0.332 |
| noise_both_snr-5 | 10160 | 18707 | 2678 | 0.318 | 0.093 | 0.589 | 0.085 | 0.058 | 0.308 |
| flatline_vib | 13803 | 13247 | 4494 | 0.713 | 0.122 | 0.165 | 0.436 | 0.212 | 0.489 |
| flatline_cur | 16163 | 10379 | 5003 | 0.764 | 0.163 | 0.073 | 0.228 | 0.144 | 0.624 |
| flatline_both | 0 | 0 | 31545 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | n/a |
| dropout_vib | 13803 | 13247 | 4494 | 0.713 | 0.122 | 0.165 | 0.436 | 0.212 | 0.489 |
| dropout_cur | 16163 | 10379 | 5003 | 0.764 | 0.163 | 0.073 | 0.228 | 0.144 | 0.624 |
| dropout_both | 0 | 0 | 31545 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | n/a |
| clip_vib_0.5 | 14670 | 12013 | 4862 | 0.671 | 0.144 | 0.186 | 0.404 | 0.190 | 0.533 |
| clip_vib_0.2 | 13803 | 13247 | 4494 | 0.713 | 0.122 | 0.165 | 0.436 | 0.212 | 0.489 |
| clip_cur_0.5 | 16163 | 10379 | 5003 | 0.764 | 0.163 | 0.073 | 0.228 | 0.144 | 0.624 |
| clip_cur_0.2 | 16163 | 10379 | 5003 | 0.764 | 0.163 | 0.073 | 0.228 | 0.144 | 0.624 |

### Abstention trade-off: routing without abstention vs full system (decision cost: lower is better)

| scenario | system | system macro-F1 | accepted macro-F1 | coverage | inspection rate | healthy false alarm | faults accepted as healthy | decision cost |
|---|---|---|---|---|---|---|---|---|
| clean | Routing (no abstention) | 0.598 | 0.598 | 1.000 | 0.000 | 0.282 | 0.139 | 0.5165 |
| clean | Full system (routing + abstention) | 0.540 | 0.604 | 0.811 | 0.189 | 0.184 | 0.111 | 0.4617 |
| vib_missing | Routing (no abstention) | 0.473 | 0.473 | 1.000 | 0.000 | 0.617 | 0.193 | 0.6562 |
| vib_missing | Full system (routing + abstention) | 0.451 | 0.489 | 0.858 | 0.142 | 0.436 | 0.165 | 0.5835 |
| cur_missing | Routing (no abstention) | 0.610 | 0.610 | 1.000 | 0.000 | 0.272 | 0.103 | 0.4841 |
| cur_missing | Full system (routing + abstention) | 0.571 | 0.624 | 0.841 | 0.159 | 0.228 | 0.073 | 0.4248 |

Per (fold, seed) unit: decision cost of the full system minus routing without abstention (negative = abstention lowered the cost). Folds are the independent units; seeds share test bearings.

| scenario | units lower / equal / higher cost (of n) | mean difference | per-fold mean difference (seeds averaged) |
|---|---|---|---|
| clean | 13 / 4 / 1 (of 18) | -0.0558 | f0: -0.117, f1: -0.021, f2: -0.001, f3: -0.064, f4: -0.068, f5: -0.064 |
| vib_missing | 10 / 8 / 0 (of 18) | -0.0732 | f0: -0.113, f1: -0.036, f2: -0.057, f3: -0.105, f4: +0.000, f5: -0.128 |
| cur_missing | 13 / 4 / 1 (of 18) | -0.0600 | f0: -0.139, f1: -0.021, f2: -0.001, f3: -0.111, f4: -0.055, f5: -0.034 |

Reference (arithmetic on the saved counts, not an experiment): expected cost if the same fraction of windows were sent to inspection independently of correctness, = coverage x cost(no abstention) + (1 - coverage) x 0.25. A full-system cost close to this reference means the cost gain comes from replacing average-cost windows by 0.25-cost inspections, not from the confidence ranking errors. For comparison, inspecting every window costs 0.25.

| scenario | full system cost | random-abstention reference |
|---|---|---|
| clean | 0.4617 | 0.4660 |
| cur_missing | 0.4248 | 0.4466 |
| vib_missing | 0.5835 | 0.5976 |

## Protocol B

### Clean held-out bearings

| model | macro-F1 (pooled) | between-fold SD | fold-seed unit SD | seed SD | bearing-balanced recall [95% cluster-bootstrap] | aggregate fault recall | healthy false-alarm | coverage | accepted macro-F1 | decision cost | correct / wrong / inspect |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RF vib | 0.518 | 0.243 | 0.222 | 0 (deterministic RF) | 0.572 [0.454, 0.688] | 0.633 | 0.094 | 1.000 | 0.518 | 0.7456 | 4269 / 3666 / 0 |
| RF cur | 0.370 | 0.211 | 0.193 | 0 (deterministic RF) | 0.388 [0.243, 0.538] | 0.998 | 0.893 | 1.000 | 0.370 | 0.5757 | 3380 / 4555 / 0 |
| RF combined | 0.529 | 0.196 | 0.179 | 0 (deterministic RF) | 0.581 [0.462, 0.692] | 0.735 | 0.132 | 1.000 | 0.529 | 0.6561 | 4357 / 3578 / 0 |
| CNN vib | 0.438 | 0.141 | 0.160 | 0.024 | 0.490 [0.349, 0.634] | 0.620 | 0.222 | 1.000 | 0.438 | 0.8485 | 3533 / 4402 / 0 |
| CNN cur | 0.254 | 0.075 | 0.110 | 0.015 | 0.352 [0.250, 0.454] | 0.474 | 0.444 | 1.000 | 0.254 | 1.0618 | 2735 / 5200 / 0 |
| Std fusion | 0.378 | 0.114 | 0.169 | 0.020 | 0.448 [0.306, 0.578] | 0.465 | 0.176 | 1.000 | 0.378 | 1.0201 | 3123 / 4812 / 0 |
| Masked fusion | 0.391 | 0.155 | 0.162 | 0.017 | 0.466 [0.341, 0.597] | 0.618 | 0.193 | 1.000 | 0.391 | 0.8644 | 3421 / 4514 / 0 |
| Std fusion + quality gate | 0.378 | 0.114 | 0.169 | 0.020 | 0.448 [0.306, 0.578] | 0.465 | 0.176 | 1.000 | 0.378 | 1.0199 | 3124 / 4811 / 0 |
| Masked fusion + quality gate | 0.366 | 0.184 | 0.185 | 0.015 | 0.426 [0.294, 0.560] | 0.618 | 0.314 | 1.000 | 0.366 | 0.8916 | 3203 / 4732 / 0 |
| Unimodal experts + quality gate | 0.363 | 0.121 | 0.175 | 0.016 | 0.421 [0.284, 0.557] | 0.465 | 0.257 | 1.000 | 0.363 | 1.0383 | 2978 / 4957 / 0 |
| Routing (no abstention) | 0.359 | 0.127 | 0.148 | 0.019 | 0.419 [0.277, 0.561] | 0.574 | 0.294 | 1.000 | 0.359 | 0.9406 | 3086 / 4849 / 0 |
| Full system (routing + abstention) | 0.335 | 0.136 | 0.147 | 0.023 | 0.364 [0.228, 0.508] | 0.434 | 0.214 | 0.823 | 0.369 | 0.8310 | 2592 / 3938 / 1405 |

Per-class recall (clean):

| model | healthy | outer_ring | inner_ring |
|---|---|---|---|
| RF vib | 0.906 | 0.551 | 0.269 |
| RF cur | 0.107 | 0.485 | 0.565 |
| RF combined | 0.868 | 0.593 | 0.272 |
| CNN vib | 0.778 | 0.376 | 0.310 |
| CNN cur | 0.556 | 0.494 | 0.000 |
| Std fusion | 0.824 | 0.318 | 0.199 |
| Masked fusion | 0.807 | 0.479 | 0.110 |
| Std fusion + quality gate | 0.824 | 0.318 | 0.199 |
| Masked fusion + quality gate | 0.686 | 0.479 | 0.110 |
| Unimodal experts + quality gate | 0.743 | 0.318 | 0.199 |
| Routing (no abstention) | 0.706 | 0.421 | 0.128 |
| Full system (routing + abstention) | 0.654 | 0.309 | 0.126 |

### Scenario table (system macro-F1; coverage in parentheses for the full system)

| scenario | RF combined | CNN vib | CNN cur | Std fusion | Masked fusion | Masked fusion + quality gate | Unimodal experts + quality gate | Routing (no abstention) | Full system (routing + abstention) |
|---|---|---|---|---|---|---|---|---|---|
| clean | 0.529 | 0.438 | 0.254 | 0.378 | 0.391 | 0.366 | 0.363 | 0.359 | 0.335 (0.82) |
| vib_missing | 0.253 | 0.000 | 0.254 | 0.316 | 0.287 | 0.287 | 0.254 | 0.277 | 0.247 (0.89) |
| cur_missing | 0.450 | 0.438 | 0.000 | 0.477 | 0.410 | 0.391 | 0.427 | 0.416 | 0.363 (0.76) |

### Full system outcome breakdown by scenario

| scenario | correct | wrong | inspect | fault recall | faults inspected | faults accepted as healthy | healthy false alarm | healthy inspected | accepted macro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| clean | 2592 | 3938 | 1405 | 0.434 | 0.190 | 0.376 | 0.214 | 0.132 | 0.369 |
| vib_missing | 2408 | 4659 | 868 | 0.406 | 0.095 | 0.499 | 0.341 | 0.159 | 0.262 |
| cur_missing | 2610 | 3408 | 1917 | 0.442 | 0.246 | 0.312 | 0.131 | 0.225 | 0.420 |

### Abstention trade-off: routing without abstention vs full system (decision cost: lower is better)

| scenario | system | system macro-F1 | accepted macro-F1 | coverage | inspection rate | healthy false alarm | faults accepted as healthy | decision cost |
|---|---|---|---|---|---|---|---|---|
| clean | Routing (no abstention) | 0.359 | 0.359 | 1.000 | 0.000 | 0.294 | 0.426 | 0.9406 |
| clean | Full system (routing + abstention) | 0.335 | 0.369 | 0.823 | 0.177 | 0.214 | 0.376 | 0.8310 |
| vib_missing | Routing (no abstention) | 0.277 | 0.278 | 1.000 | 0.000 | 0.426 | 0.528 | 1.0513 |
| vib_missing | Full system (routing + abstention) | 0.247 | 0.262 | 0.891 | 0.109 | 0.341 | 0.499 | 1.0006 |
| cur_missing | Routing (no abstention) | 0.416 | 0.422 | 0.973 | 0.027 | 0.202 | 0.372 | 0.8463 |
| cur_missing | Full system (routing + abstention) | 0.363 | 0.420 | 0.758 | 0.242 | 0.131 | 0.312 | 0.7308 |

Per (fold, seed) unit: decision cost of the full system minus routing without abstention (negative = abstention lowered the cost). Folds are the independent units; seeds share test bearings.

| scenario | units lower / equal / higher cost (of n) | mean difference | per-fold mean difference (seeds averaged) |
|---|---|---|---|
| clean | 12 / 5 / 1 (of 18) | -0.1111 | f0: -0.068, f1: -0.223, f2: +0.000, f3: -0.049, f4: -0.284, f5: -0.043 |
| vib_missing | 3 / 15 / 0 (of 18) | -0.0568 | f0: +0.000, f1: +0.000, f2: +0.000, f3: -0.116, f4: +0.000, f5: -0.225 |
| cur_missing | 11 / 5 / 2 (of 18) | -0.1165 | f0: -0.004, f1: -0.308, f2: -0.008, f3: -0.206, f4: -0.116, f5: -0.057 |

Reference (arithmetic on the saved counts, not an experiment): expected cost if the same fraction of windows were sent to inspection independently of correctness, = coverage x cost(no abstention) + (1 - coverage) x 0.25. A full-system cost close to this reference means the cost gain comes from replacing average-cost windows by 0.25-cost inspections, not from the confidence ranking errors. For comparison, inspecting every window costs 0.25.

| scenario | full system cost | random-abstention reference |
|---|---|---|
| clean | 0.8310 | 0.8172 |
| cur_missing | 0.7308 | 0.7027 |
| vib_missing | 1.0006 | 0.9630 |

## Per-fold clean macro-F1, protocol A (mean over seeds [min, max])

| model | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|---|
| RF combined | 0.87 [0.87, 0.87] | 0.87 [0.87, 0.87] | 0.73 [0.73, 0.73] | 0.40 [0.40, 0.40] | 0.67 [0.67, 0.67] | 0.26 [0.26, 0.26] |
| CNN vib | 0.67 [0.54, 0.74] | 0.74 [0.73, 0.76] | 0.64 [0.55, 0.68] | 0.52 [0.41, 0.59] | 0.54 [0.50, 0.64] | 0.37 [0.36, 0.38] |
| CNN cur | 0.48 [0.27, 0.73] | 0.38 [0.22, 0.47] | 0.23 [0.15, 0.32] | 0.53 [0.49, 0.59] | 0.74 [0.63, 0.82] | 0.33 [0.29, 0.35] |
| Std fusion | 0.65 [0.57, 0.78] | 0.64 [0.47, 0.76] | 0.63 [0.56, 0.71] | 0.52 [0.43, 0.60] | 0.56 [0.51, 0.63] | 0.37 [0.35, 0.39] |
| Masked fusion | 0.73 [0.57, 0.84] | 0.70 [0.65, 0.77] | 0.65 [0.60, 0.70] | 0.52 [0.50, 0.54] | 0.56 [0.47, 0.64] | 0.38 [0.35, 0.39] |
| Routing (no abstention) | 0.67 [0.57, 0.84] | 0.70 [0.65, 0.76] | 0.62 [0.60, 0.64] | 0.52 [0.43, 0.60] | 0.56 [0.47, 0.64] | 0.36 [0.35, 0.39] |
| Full system (routing + abstention) | 0.63 [0.50, 0.81] | 0.66 [0.65, 0.68] | 0.62 [0.60, 0.64] | 0.20 [0.14, 0.24] | 0.50 [0.42, 0.59] | 0.32 [0.30, 0.35] |

## Per-fold clean macro-F1, protocol B (mean over seeds [min, max])

| model | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|---|
| RF combined | 0.31 [0.31, 0.31] | 0.50 [0.50, 0.50] | 0.72 [0.72, 0.72] | 0.47 [0.47, 0.47] | 0.75 [0.75, 0.75] | 0.28 [0.28, 0.28] |
| CNN vib | 0.17 [0.14, 0.22] | 0.52 [0.34, 0.67] | 0.48 [0.46, 0.49] | 0.25 [0.16, 0.36] | 0.47 [0.24, 0.62] | 0.39 [0.38, 0.39] |
| CNN cur | 0.16 [0.11, 0.19] | 0.11 [0.11, 0.11] | 0.14 [0.11, 0.19] | 0.22 [0.22, 0.22] | 0.16 [0.13, 0.22] | 0.32 [0.13, 0.60] |
| Std fusion | 0.27 [0.14, 0.36] | 0.44 [0.12, 0.66] | 0.36 [0.11, 0.49] | 0.22 [0.14, 0.38] | 0.14 [0.13, 0.14] | 0.38 [0.37, 0.39] |
| Masked fusion | 0.14 [0.14, 0.14] | 0.33 [0.15, 0.47] | 0.50 [0.49, 0.51] | 0.44 [0.38, 0.56] | 0.21 [0.13, 0.29] | 0.51 [0.39, 0.59] |
| Routing (no abstention) | 0.13 [0.04, 0.30] | 0.33 [0.12, 0.47] | 0.49 [0.49, 0.49] | 0.30 [0.15, 0.38] | 0.21 [0.13, 0.29] | 0.38 [0.37, 0.39] |
| Full system (routing + abstention) | 0.13 [0.04, 0.30] | 0.17 [0.08, 0.31] | 0.49 [0.49, 0.49] | 0.26 [0.16, 0.39] | 0.20 [0.13, 0.26] | 0.37 [0.34, 0.39] |

## Per held-out bearing, clean, protocol A (correct-diagnosis rate, mean over seeds)

| bearing | class | RF combined | CNN vib | CNN cur | Std fusion | Masked fusion | Routing (no abstention) | Full system (routing + abstention) |
|---|---|---|---|---|---|---|---|---|
| K001 | healthy | 0.92 | 0.98 | 0.77 | 0.96 | 0.80 | 0.80 | 0.68 |
| K002 | healthy | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 |
| K003 | healthy | 1.00 | 0.78 | 0.31 | 0.57 | 0.87 | 0.75 | 0.64 |
| K004 | healthy | 0.73 | 0.68 | 0.82 | 1.00 | 0.99 | 1.00 | 1.00 |
| K005 | healthy | 0.52 | 0.84 | 0.10 | 0.73 | 1.00 | 0.73 | 0.18 |
| K006 | healthy | 1.00 | 1.00 | 0.19 | 0.99 | 1.00 | 1.00 | 1.00 |
| KA01 | outer_ring | 0.67 | 0.15 | 0.85 | 0.18 | 0.31 | 0.31 | 0.24 |
| KA03 | outer_ring | 0.00 | 0.06 | 0.23 | 0.09 | 0.00 | 0.00 | 0.00 |
| KA04 | outer_ring | 0.30 | 0.33 | 0.00 | 0.33 | 0.17 | 0.22 | 0.08 |
| KA05 | outer_ring | 0.35 | 0.73 | 0.76 | 0.92 | 0.78 | 0.92 | 0.41 |
| KA06 | outer_ring | 1.00 | 0.90 | 1.00 | 0.89 | 0.92 | 0.84 | 0.63 |
| KA07 | outer_ring | 1.00 | 0.76 | 0.05 | 0.30 | 0.55 | 0.41 | 0.35 |
| KA08 | outer_ring | 1.00 | 1.00 | 0.66 | 0.99 | 0.93 | 0.94 | 0.94 |
| KA09 | outer_ring | 0.91 | 0.77 | 0.67 | 0.79 | 0.95 | 0.93 | 0.80 |
| KA15 | outer_ring | 0.77 | 0.00 | 0.46 | 0.00 | 0.00 | 0.00 | 0.00 |
| KA16 | outer_ring | 0.65 | 0.91 | 0.99 | 0.91 | 0.78 | 0.83 | 0.83 |
| KA22 | outer_ring | 0.88 | 0.02 | 0.92 | 0.05 | 0.36 | 0.05 | 0.00 |
| KA30 | outer_ring | 0.01 | 0.13 | 0.45 | 0.25 | 0.23 | 0.23 | 0.15 |
| KI01 | inner_ring | 0.89 | 0.30 | 0.03 | 0.25 | 0.44 | 0.24 | 0.24 |
| KI03 | inner_ring | 0.00 | 0.37 | 0.81 | 0.30 | 0.09 | 0.30 | 0.03 |
| KI05 | inner_ring | 1.00 | 0.96 | 0.68 | 0.90 | 0.95 | 0.97 | 0.96 |
| KI07 | inner_ring | 0.91 | 0.39 | 0.58 | 0.27 | 0.51 | 0.35 | 0.19 |
| KI08 | inner_ring | 0.96 | 0.92 | 0.90 | 0.81 | 0.83 | 0.83 | 0.69 |
| KI16 | inner_ring | 0.95 | 0.77 | 0.00 | 0.82 | 0.88 | 0.89 | 0.88 |
| KI17 | inner_ring | 0.99 | 0.54 | 0.50 | 0.45 | 0.62 | 0.64 | 0.61 |
| KI18 | inner_ring | 0.89 | 0.85 | 0.30 | 0.86 | 0.68 | 0.68 | 0.52 |
| KI21 | inner_ring | 0.00 | 1.00 | 0.40 | 1.00 | 1.00 | 1.00 | 0.91 |

## Per held-out bearing, clean, protocol B (correct-diagnosis rate, mean over seeds)

| bearing | class | RF combined | CNN vib | CNN cur | Std fusion | Masked fusion | Routing (no abstention) | Full system (routing + abstention) |
|---|---|---|---|---|---|---|---|---|
| K001 | healthy | 0.99 | 1.00 | 0.67 | 1.00 | 1.00 | 1.00 | 1.00 |
| K002 | healthy | 1.00 | 0.00 | 0.67 | 0.00 | 0.23 | 0.00 | 0.00 |
| K003 | healthy | 1.00 | 1.00 | 1.00 | 0.94 | 0.72 | 0.72 | 0.41 |
| K004 | healthy | 0.46 | 0.67 | 0.33 | 1.00 | 1.00 | 0.52 | 0.52 |
| K005 | healthy | 0.76 | 1.00 | 0.00 | 1.00 | 0.97 | 1.00 | 1.00 |
| K006 | healthy | 1.00 | 1.00 | 0.67 | 1.00 | 0.93 | 1.00 | 1.00 |
| KA01 | outer_ring | 1.00 | 0.00 | 0.33 | 0.00 | 0.00 | 0.00 | 0.00 |
| KA03 | outer_ring | 0.84 | 1.00 | 0.33 | 0.67 | 1.00 | 1.00 | 1.00 |
| KA04 | outer_ring | 0.12 | 0.66 | 0.00 | 0.50 | 0.51 | 0.51 | 0.01 |
| KA05 | outer_ring | 0.79 | 0.00 | 1.00 | 0.00 | 0.31 | 0.00 | 0.00 |
| KA06 | outer_ring | 0.00 | 1.00 | 0.67 | 0.95 | 0.99 | 0.95 | 0.86 |
| KA07 | outer_ring | 0.57 | 0.00 | 0.67 | 0.00 | 0.00 | 0.00 | 0.00 |
| KA08 | outer_ring | 0.77 | 0.28 | 0.00 | 0.67 | 0.70 | 0.67 | 0.39 |
| KA09 | outer_ring | 0.68 | 0.00 | 0.67 | 0.00 | 0.00 | 0.00 | 0.00 |
| KA15 | outer_ring | 0.51 | 0.00 | 0.67 | 0.00 | 0.00 | 0.00 | 0.00 |
| KA16 | outer_ring | 0.88 | 0.91 | 0.33 | 0.67 | 1.00 | 1.00 | 1.00 |
| KA22 | outer_ring | 0.99 | 0.27 | 1.00 | 0.33 | 1.00 | 0.67 | 0.33 |
| KA30 | outer_ring | 0.00 | 0.36 | 0.33 | 0.00 | 0.24 | 0.24 | 0.10 |
| KI01 | inner_ring | 0.79 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| KI03 | inner_ring | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| KI05 | inner_ring | 0.00 | 0.11 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| KI07 | inner_ring | 0.04 | 0.09 | 0.00 | 0.17 | 0.00 | 0.17 | 0.16 |
| KI08 | inner_ring | 0.97 | 0.57 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| KI16 | inner_ring | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| KI17 | inner_ring | 0.62 | 0.65 | 0.00 | 0.33 | 0.01 | 0.01 | 0.00 |
| KI18 | inner_ring | 0.07 | 0.42 | 0.00 | 0.34 | 0.00 | 0.00 | 0.00 |
| KI21 | inner_ring | 0.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## Healthy false-alarm rate by operating condition (clean; denominator = all healthy windows of that condition)

Protocol A: false-alarm rate (macro-F1 in parentheses)

| condition | RF combined | CNN vib | CNN cur | Std fusion | Masked fusion | Routing (no abstention) | Full system (routing + abstention) |
|---|---|---|---|---|---|---|---|
| N09_M07_F10 | 0.205 (0.71) | 0.222 (0.59) | 0.661 (0.47) | 0.268 (0.57) | 0.196 (0.57) | 0.230 (0.59) | 0.106 (0.47) |
| N15_M01_F10 | 0.489 (0.66) | 0.359 (0.61) | 0.641 (0.53) | 0.310 (0.57) | 0.236 (0.65) | 0.319 (0.60) | 0.227 (0.56) |
| N15_M07_F04 | 0.169 (0.71) | 0.221 (0.65) | 0.560 (0.45) | 0.280 (0.58) | 0.188 (0.62) | 0.269 (0.59) | 0.187 (0.54) |
| N15_M07_F10 | 0.355 (0.69) | 0.331 (0.63) | 0.656 (0.42) | 0.289 (0.62) | 0.261 (0.66) | 0.312 (0.62) | 0.217 (0.58) |

Protocol B: false-alarm rate (macro-F1 in parentheses)

| condition | RF combined | CNN vib | CNN cur | Std fusion | Masked fusion | Routing (no abstention) | Full system (routing + abstention) |
|---|---|---|---|---|---|---|---|
| N09_M07_F10 | 0.132 (0.53) | 0.222 (0.44) | 0.444 (0.25) | 0.176 (0.38) | 0.193 (0.39) | 0.294 (0.36) | 0.214 (0.34) |

## Condition shift: same held-out bearings and condition, with vs. without that condition in training

Held-out condition: N09_M07_F10. Protocol A trains on all four conditions (other bearings); protocol B never sees the held-out condition in training or validation.

| model | scenario | A (condition seen) macro-F1 | B (condition held out) macro-F1 |
|---|---|---|---|
| RF combined | clean | 0.710 | 0.529 |
| CNN vib | clean | 0.585 | 0.438 |
| CNN cur | clean | 0.468 | 0.254 |
| Std fusion | clean | 0.572 | 0.378 |
| Masked fusion | clean | 0.571 | 0.391 |
| Routing (no abstention) | clean | 0.586 | 0.359 |
| Full system (routing + abstention) | clean | 0.473 | 0.335 |
| RF combined | vib_missing | 0.302 | 0.253 |
| CNN vib | vib_missing | 0.000 | 0.000 |
| CNN cur | vib_missing | 0.468 | 0.254 |
| Std fusion | vib_missing | 0.395 | 0.316 |
| Masked fusion | vib_missing | 0.405 | 0.287 |
| Routing (no abstention) | vib_missing | 0.453 | 0.277 |
| Full system (routing + abstention) | vib_missing | 0.428 | 0.247 |
| RF combined | cur_missing | 0.474 | 0.450 |
| CNN vib | cur_missing | 0.585 | 0.438 |
| CNN cur | cur_missing | 0.000 | 0.000 |
| Std fusion | cur_missing | 0.509 | 0.477 |
| Masked fusion | cur_missing | 0.589 | 0.410 |
| Routing (no abstention) | cur_missing | 0.583 | 0.416 |
| Full system (routing + abstention) | cur_missing | 0.513 | 0.363 |

## Paired comparisons (unit = held-out bearing; identical test windows)

d = per-bearing correct-diagnosis rate of A minus B (mean over seeds). Wilcoxon p is exploratory and uncorrected for the many comparisons. Fold-seed units: pooled macro-F1 difference per (fold, seed).

| protocol | comparison (A vs B) | scenario | mean d | median d | bearings A better / B better (of n) | Wilcoxon p | mean macro-F1 diff over fold-seed units | units A better |
|---|---|---|---|---|---|---|---|---|
| A | masked vs standard fusion (raw) | clean | +0.038 | +0.006 | 13 / 10 (of 27) | 0.252 | +0.027 | 12/18 |
| A | masked vs standard fusion (raw) | vib_missing | +0.045 | +0.000 | 13 / 11 (of 27) | 0.353 | +0.017 | 12/18 |
| A | masked vs standard fusion (raw) | cur_missing | +0.057 | +0.080 | 15 / 6 (of 27) | 0.026 | +0.043 | 9/18 |
| A | masked vs standard fusion (raw) | noise_vib_snr10 | +0.028 | +0.001 | 13 / 9 (of 27) | 0.396 | +0.013 | 12/18 |
| A | masked vs standard fusion (raw) | noise_vib_snr0 | -0.044 | +0.000 | 11 / 10 (of 27) | 0.623 | -0.066 | 5/18 |
| A | masked vs standard fusion (raw) | noise_cur_snr10 | +0.031 | +0.000 | 11 / 10 (of 27) | 0.375 | +0.022 | 12/18 |
| A | masked vs standard fusion (raw) | noise_cur_snr0 | +0.058 | +0.012 | 14 / 9 (of 27) | 0.141 | +0.061 | 12/18 |
| A | masked vs standard fusion (raw) | noise_both_snr0 | +0.020 | +0.000 | 9 / 13 (of 27) | 0.853 | +0.028 | 11/18 |
| A | masked vs standard fusion (raw) | flatline_vib | +0.026 | +0.032 | 15 / 8 (of 27) | 0.269 | +0.021 | 10/18 |
| A | masked vs standard fusion (raw) | flatline_cur | +0.004 | +0.015 | 14 / 11 (of 27) | 0.804 | -0.006 | 10/18 |
| A | masked vs standard fusion (raw) | dropout_vib | +0.065 | +0.007 | 13 / 8 (of 27) | 0.182 | +0.060 | 12/18 |
| A | masked vs standard fusion (raw) | dropout_cur | +0.023 | +0.000 | 11 / 10 (of 27) | 0.458 | +0.014 | 8/18 |
| A | masked vs standard fusion (raw) | clip_vib_0.5 | +0.049 | +0.012 | 14 / 9 (of 27) | 0.188 | +0.040 | 13/18 |
| A | masked vs standard fusion (raw) | clip_cur_0.5 | +0.056 | +0.035 | 15 / 9 (of 27) | 0.107 | +0.030 | 11/18 |
| A | quality gate on masked fusion | clean | +0.000 | +0.000 | 0 / 0 (of 27) | n/a | +0.000 | 1/18 |
| A | quality gate on masked fusion | vib_missing | +0.000 | +0.000 | 0 / 0 (of 27) | n/a | +0.000 | 1/18 |
| A | quality gate on masked fusion | cur_missing | +0.000 | +0.000 | 0 / 0 (of 27) | n/a | +0.000 | 0/18 |
| A | quality gate on masked fusion | noise_vib_snr10 | +0.000 | +0.000 | 0 / 0 (of 27) | n/a | +0.000 | 1/18 |
| A | quality gate on masked fusion | noise_vib_snr0 | +0.000 | +0.000 | 0 / 0 (of 27) | n/a | +0.000 | 3/18 |
| A | quality gate on masked fusion | noise_cur_snr10 | +0.000 | +0.000 | 0 / 0 (of 27) | n/a | +0.000 | 2/18 |
| A | quality gate on masked fusion | noise_cur_snr0 | +0.000 | +0.000 | 0 / 0 (of 27) | n/a | +0.000 | 3/18 |
| A | quality gate on masked fusion | noise_both_snr0 | +0.000 | +0.000 | 0 / 0 (of 27) | n/a | +0.000 | 3/18 |
| A | quality gate on masked fusion | flatline_vib | +0.127 | +0.223 | 16 / 11 (of 27) | 0.091 | +0.054 | 13/18 |
| A | quality gate on masked fusion | flatline_cur | +0.197 | +0.276 | 20 / 7 (of 27) | 0.008 | +0.217 | 17/18 |
| A | quality gate on masked fusion | dropout_vib | -0.124 | -0.008 | 11 / 13 (of 27) | 0.258 | -0.200 | 0/18 |
| A | quality gate on masked fusion | dropout_cur | +0.021 | +0.000 | 9 / 10 (of 27) | 0.768 | +0.021 | 11/18 |
| A | quality gate on masked fusion | clip_vib_0.5 | -0.120 | -0.080 | 11 / 15 (of 27) | 0.123 | -0.176 | 0/18 |
| A | quality gate on masked fusion | clip_cur_0.5 | +0.018 | +0.000 | 10 / 9 (of 27) | 0.601 | +0.019 | 11/18 |
| A | validated routing vs masked fusion alone | clean | -0.028 | +0.000 | 9 / 8 (of 27) | 0.541 | -0.017 | 3/18 |
| A | validated routing vs masked fusion alone | vib_missing | +0.024 | +0.000 | 13 / 12 (of 27) | 0.874 | +0.082 | 7/18 |
| A | validated routing vs masked fusion alone | cur_missing | -0.037 | +0.000 | 11 / 12 (of 27) | 0.223 | -0.029 | 5/18 |
| A | validated routing vs masked fusion alone | noise_vib_snr10 | -0.022 | +0.000 | 5 / 9 (of 27) | 0.452 | -0.007 | 3/18 |
| A | validated routing vs masked fusion alone | noise_vib_snr0 | +0.034 | +0.000 | 9 / 7 (of 27) | 0.475 | +0.048 | 7/18 |
| A | validated routing vs masked fusion alone | noise_cur_snr10 | -0.030 | +0.000 | 7 / 9 (of 27) | 0.169 | -0.023 | 3/18 |
| A | validated routing vs masked fusion alone | noise_cur_snr0 | -0.048 | +0.000 | 5 / 9 (of 27) | 0.145 | -0.052 | 2/18 |
| A | validated routing vs masked fusion alone | noise_both_snr0 | -0.015 | +0.000 | 11 / 7 (of 27) | 0.956 | -0.021 | 5/18 |
| A | validated routing vs masked fusion alone | flatline_vib | +0.151 | +0.144 | 17 / 10 (of 27) | 0.052 | +0.136 | 14/18 |
| A | validated routing vs masked fusion alone | flatline_cur | +0.160 | +0.188 | 19 / 8 (of 27) | 0.041 | +0.189 | 17/18 |
| A | validated routing vs masked fusion alone | dropout_vib | -0.100 | -0.008 | 12 / 13 (of 27) | 0.336 | -0.118 | 3/18 |
| A | validated routing vs masked fusion alone | dropout_cur | -0.016 | -0.000 | 9 / 13 (of 27) | 0.584 | -0.008 | 9/18 |
| A | validated routing vs masked fusion alone | clip_vib_0.5 | -0.090 | -0.073 | 9 / 16 (of 27) | 0.202 | -0.102 | 3/18 |
| A | validated routing vs masked fusion alone | clip_cur_0.5 | -0.019 | -0.009 | 7 / 13 (of 27) | 0.315 | -0.009 | 10/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | clean | -0.038 | -0.006 | 10 / 13 (of 27) | 0.252 | -0.027 | 6/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | vib_missing | +0.028 | +0.022 | 14 / 10 (of 27) | 0.874 | +0.084 | 9/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | cur_missing | -0.032 | +0.000 | 11 / 12 (of 27) | 0.367 | -0.023 | 8/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | noise_vib_snr10 | -0.028 | -0.001 | 9 / 13 (of 27) | 0.396 | -0.013 | 6/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | noise_vib_snr0 | +0.044 | +0.000 | 10 / 11 (of 27) | 0.643 | +0.066 | 13/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | noise_cur_snr10 | -0.031 | +0.000 | 10 / 11 (of 27) | 0.375 | -0.022 | 6/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | noise_cur_snr0 | -0.058 | -0.012 | 9 / 14 (of 27) | 0.141 | -0.061 | 5/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | noise_both_snr0 | -0.020 | +0.000 | 13 / 9 (of 27) | 0.853 | -0.028 | 7/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | flatline_vib | +0.028 | +0.022 | 14 / 10 (of 27) | 0.874 | +0.084 | 9/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | flatline_cur | -0.032 | +0.000 | 11 / 12 (of 27) | 0.367 | -0.023 | 8/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | dropout_vib | +0.028 | +0.022 | 14 / 10 (of 27) | 0.874 | +0.084 | 9/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | dropout_cur | -0.032 | +0.000 | 11 / 12 (of 27) | 0.367 | -0.023 | 8/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | clip_vib_0.5 | +0.031 | +0.001 | 11 / 12 (of 27) | 1.000 | +0.075 | 9/18 |
| A | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | clip_cur_0.5 | -0.032 | +0.000 | 11 / 12 (of 27) | 0.367 | -0.023 | 8/18 |
| A | abstention (system macro-F1; inspection = not correct) | clean | -0.108 | -0.067 | 0 / 18 (of 27) | 0.000 | -0.082 | 0/18 |
| A | abstention (system macro-F1; inspection = not correct) | vib_missing | -0.056 | -0.029 | 0 / 16 (of 27) | 0.000 | -0.031 | 1/18 |
| A | abstention (system macro-F1; inspection = not correct) | cur_missing | -0.083 | -0.052 | 0 / 19 (of 27) | 0.000 | -0.052 | 0/18 |
| A | abstention (system macro-F1; inspection = not correct) | noise_vib_snr10 | -0.108 | -0.080 | 0 / 17 (of 27) | 0.000 | -0.077 | 1/18 |
| A | abstention (system macro-F1; inspection = not correct) | noise_vib_snr0 | -0.094 | -0.036 | 0 / 16 (of 27) | 0.000 | -0.066 | 1/18 |
| A | abstention (system macro-F1; inspection = not correct) | noise_cur_snr10 | -0.087 | -0.067 | 0 / 16 (of 27) | 0.000 | -0.059 | 0/18 |
| A | abstention (system macro-F1; inspection = not correct) | noise_cur_snr0 | -0.038 | -0.023 | 0 / 15 (of 27) | 0.000 | -0.021 | 3/18 |
| A | abstention (system macro-F1; inspection = not correct) | noise_both_snr0 | -0.042 | -0.010 | 0 / 14 (of 27) | 0.000 | -0.033 | 4/18 |
| A | abstention (system macro-F1; inspection = not correct) | flatline_vib | -0.056 | -0.029 | 0 / 16 (of 27) | 0.000 | -0.031 | 1/18 |
| A | abstention (system macro-F1; inspection = not correct) | flatline_cur | -0.083 | -0.052 | 0 / 19 (of 27) | 0.000 | -0.052 | 0/18 |
| A | abstention (system macro-F1; inspection = not correct) | dropout_vib | -0.056 | -0.029 | 0 / 16 (of 27) | 0.000 | -0.031 | 1/18 |
| A | abstention (system macro-F1; inspection = not correct) | dropout_cur | -0.083 | -0.052 | 0 / 19 (of 27) | 0.000 | -0.052 | 0/18 |
| A | abstention (system macro-F1; inspection = not correct) | clip_vib_0.5 | -0.071 | -0.043 | 0 / 20 (of 27) | 0.000 | -0.041 | 1/18 |
| A | abstention (system macro-F1; inspection = not correct) | clip_cur_0.5 | -0.083 | -0.052 | 0 / 19 (of 27) | 0.000 | -0.052 | 0/18 |
| A | masked fusion vs RF combined features | clean | -0.061 | -0.073 | 8 / 16 (of 27) | 0.199 | -0.045 | 6/18 |
| A | masked fusion vs RF combined features | vib_missing | +0.002 | +0.000 | 13 / 12 (of 27) | 0.901 | +0.013 | 10/18 |
| A | masked fusion vs RF combined features | cur_missing | +0.187 | +0.030 | 14 / 10 (of 27) | 0.089 | +0.229 | 15/18 |
| A | masked fusion vs RF combined features | noise_vib_snr10 | -0.075 | -0.093 | 7 / 16 (of 27) | 0.143 | -0.057 | 6/18 |
| A | masked fusion vs RF combined features | noise_vib_snr0 | +0.004 | +0.004 | 13 / 13 (of 27) | 0.750 | -0.013 | 10/18 |
| A | masked fusion vs RF combined features | noise_cur_snr10 | +0.092 | +0.003 | 13 / 9 (of 27) | 0.290 | +0.092 | 9/18 |
| A | masked fusion vs RF combined features | noise_cur_snr0 | +0.021 | +0.020 | 14 / 10 (of 27) | 0.530 | +0.002 | 9/18 |
| A | masked fusion vs RF combined features | noise_both_snr0 | +0.019 | +0.007 | 13 / 11 (of 27) | 0.764 | +0.020 | 12/18 |
| A | masked fusion vs RF combined features | flatline_vib | -0.118 | -0.033 | 12 / 14 (of 27) | 0.239 | -0.061 | 5/18 |
| A | masked fusion vs RF combined features | flatline_cur | -0.009 | +0.059 | 14 / 13 (of 27) | 0.915 | -0.015 | 9/18 |
| A | masked fusion vs RF combined features | dropout_vib | -0.085 | -0.049 | 8 / 17 (of 27) | 0.105 | -0.059 | 6/18 |
| A | masked fusion vs RF combined features | dropout_cur | +0.111 | -0.032 | 11 / 14 (of 27) | 0.628 | +0.120 | 10/18 |
| A | masked fusion vs RF combined features | clip_vib_0.5 | -0.024 | +0.000 | 13 / 13 (of 27) | 0.708 | -0.008 | 8/18 |
| A | masked fusion vs RF combined features | clip_cur_0.5 | +0.047 | -0.027 | 10 / 14 (of 27) | 0.980 | +0.053 | 12/18 |
| A | full system vs RF combined features | clean | -0.197 | -0.218 | 6 / 18 (of 27) | 0.006 | -0.144 | 3/18 |
| A | full system vs RF combined features | vib_missing | -0.030 | -0.005 | 12 / 13 (of 27) | 0.750 | +0.065 | 14/18 |
| A | full system vs RF combined features | cur_missing | +0.067 | +0.007 | 12 / 10 (of 27) | 0.584 | +0.148 | 14/18 |
| A | full system vs RF combined features | noise_vib_snr10 | -0.205 | -0.221 | 5 / 18 (of 27) | 0.004 | -0.141 | 2/18 |
| A | full system vs RF combined features | noise_vib_snr0 | -0.056 | -0.048 | 10 / 16 (of 27) | 0.220 | -0.031 | 8/18 |
| A | full system vs RF combined features | noise_cur_snr10 | -0.025 | +0.000 | 10 / 13 (of 27) | 0.634 | +0.010 | 9/18 |
| A | full system vs RF combined features | noise_cur_snr0 | -0.065 | +0.000 | 11 / 13 (of 27) | 0.422 | -0.071 | 9/18 |
| A | full system vs RF combined features | noise_both_snr0 | -0.039 | +0.000 | 10 / 13 (of 27) | 0.515 | -0.034 | 9/18 |
| A | full system vs RF combined features | flatline_vib | -0.023 | +0.015 | 14 / 13 (of 27) | 0.546 | +0.044 | 10/18 |
| A | full system vs RF combined features | flatline_cur | +0.068 | -0.001 | 12 / 13 (of 27) | 0.727 | +0.122 | 14/18 |
| A | full system vs RF combined features | dropout_vib | -0.241 | -0.182 | 8 / 18 (of 27) | 0.013 | -0.208 | 5/18 |
| A | full system vs RF combined features | dropout_cur | +0.011 | +0.000 | 11 / 13 (of 27) | 0.960 | +0.060 | 9/18 |
| A | full system vs RF combined features | clip_vib_0.5 | -0.185 | -0.184 | 9 / 17 (of 27) | 0.028 | -0.151 | 5/18 |
| A | full system vs RF combined features | clip_cur_0.5 | -0.055 | -0.053 | 9 / 16 (of 27) | 0.227 | -0.009 | 8/18 |
| B | masked vs standard fusion (raw) | clean | +0.038 | +0.000 | 9 / 6 (of 27) | 0.426 | +0.053 | 11/18 |
| B | masked vs standard fusion (raw) | vib_missing | +0.017 | +0.000 | 9 / 8 (of 27) | 0.777 | -0.006 | 8/18 |
| B | masked vs standard fusion (raw) | cur_missing | -0.049 | +0.000 | 3 / 8 (of 27) | 0.151 | -0.043 | 5/18 |
| B | quality gate on masked fusion | clean | -0.027 | +0.000 | 0 / 1 (of 27) | n/a | -0.016 | 3/18 |
| B | quality gate on masked fusion | vib_missing | +0.000 | +0.000 | 0 / 0 (of 27) | n/a | +0.000 | 1/18 |
| B | quality gate on masked fusion | cur_missing | -0.027 | +0.000 | 0 / 1 (of 27) | n/a | -0.016 | 0/18 |
| B | validated routing vs masked fusion alone | clean | -0.042 | +0.000 | 3 / 6 (of 27) | 0.278 | -0.049 | 3/18 |
| B | validated routing vs masked fusion alone | vib_missing | -0.026 | +0.000 | 5 / 7 (of 27) | 0.805 | -0.027 | 4/18 |
| B | validated routing vs masked fusion alone | cur_missing | -0.028 | +0.000 | 9 / 5 (of 27) | 0.782 | -0.022 | 4/18 |
| B | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | clean | -0.029 | +0.000 | 7 / 9 (of 27) | 0.605 | -0.048 | 4/18 |
| B | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | vib_missing | -0.038 | +0.000 | 5 / 8 (of 27) | 0.404 | -0.046 | 6/18 |
| B | std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated) | cur_missing | +0.006 | +0.000 | 10 / 5 (of 27) | 0.597 | +0.008 | 8/18 |
| B | abstention (system macro-F1; inspection = not correct) | clean | -0.062 | +0.000 | 0 / 7 (of 27) | 0.001 | -0.035 | 8/18 |
| B | abstention (system macro-F1; inspection = not correct) | vib_missing | -0.053 | +0.000 | 0 / 4 (of 27) | n/a | -0.041 | 0/18 |
| B | abstention (system macro-F1; inspection = not correct) | cur_missing | -0.093 | -0.001 | 0 / 11 (of 27) | 0.000 | -0.058 | 4/18 |
| B | masked fusion vs RF combined features | clean | -0.121 | -0.035 | 9 / 14 (of 27) | 0.247 | -0.151 | 4/18 |
| B | masked fusion vs RF combined features | vib_missing | +0.029 | +0.000 | 13 / 9 (of 27) | 0.858 | +0.005 | 11/18 |
| B | masked fusion vs RF combined features | cur_missing | -0.004 | +0.000 | 9 / 11 (of 27) | 0.869 | -0.040 | 8/18 |
| B | full system vs RF combined features | clean | -0.225 | -0.073 | 8 / 14 (of 27) | 0.068 | -0.235 | 3/18 |
| B | full system vs RF combined features | vib_missing | -0.050 | +0.000 | 12 / 10 (of 27) | 0.669 | -0.063 | 8/18 |
| B | full system vs RF combined features | cur_missing | -0.124 | -0.008 | 6 / 13 (of 27) | 0.089 | -0.120 | 4/18 |

## Quality-layer flag rates on TEST windows (fraction of windows whose modality was flagged unusable)

| protocol | scenario | vibration flagged | current flagged |
|---|---|---|---|
| A | clean | 0.000 | 0.000 |
| A | vib_missing | 1.000 | 0.000 |
| A | cur_missing | 0.000 | 1.000 |
| A | both_missing | 1.000 | 1.000 |
| A | noise_vib_snr20 | 0.000 | 0.000 |
| A | noise_vib_snr10 | 0.000 | 0.000 |
| A | noise_vib_snr5 | 0.000 | 0.000 |
| A | noise_vib_snr0 | 0.000 | 0.000 |
| A | noise_vib_snr-5 | 0.028 | 0.000 |
| A | noise_cur_snr20 | 0.000 | 0.000 |
| A | noise_cur_snr10 | 0.000 | 0.000 |
| A | noise_cur_snr5 | 0.000 | 0.000 |
| A | noise_cur_snr0 | 0.000 | 0.000 |
| A | noise_cur_snr-5 | 0.000 | 0.109 |
| A | noise_both_snr20 | 0.000 | 0.000 |
| A | noise_both_snr10 | 0.000 | 0.000 |
| A | noise_both_snr5 | 0.000 | 0.000 |
| A | noise_both_snr0 | 0.000 | 0.000 |
| A | noise_both_snr-5 | 0.028 | 0.111 |
| A | flatline_vib | 1.000 | 0.000 |
| A | flatline_cur | 0.000 | 1.000 |
| A | flatline_both | 1.000 | 1.000 |
| A | dropout_vib | 1.000 | 0.000 |
| A | dropout_cur | 0.000 | 1.000 |
| A | dropout_both | 1.000 | 1.000 |
| A | clip_vib_0.5 | 0.794 | 0.000 |
| A | clip_vib_0.2 | 1.000 | 0.000 |
| A | clip_cur_0.5 | 0.000 | 1.000 |
| A | clip_cur_0.2 | 0.000 | 1.000 |
| B | clean | 0.025 | 0.000 |
| B | vib_missing | 1.000 | 0.000 |
| B | cur_missing | 0.025 | 1.000 |

## Achieved SNR check (SNR = 10 log10(var(x) / mean(n^2)) per channel and window)

| scenario | modality | target dB | achieved min | achieved max | undefined (zero power) |
|---|---|---|---|---|---|
| noise_both_snr-5 | cur | -5 | -5.000000 | -5.000000 | 0 |
| noise_both_snr-5 | vib | -5 | -5.000000 | -5.000000 | 0 |
| noise_both_snr0 | cur | 0 | -0.000000 | 0.000000 | 0 |
| noise_both_snr0 | vib | 0 | -0.000000 | 0.000000 | 0 |
| noise_both_snr10 | cur | 10 | 10.000000 | 10.000000 | 0 |
| noise_both_snr10 | vib | 10 | 10.000000 | 10.000000 | 0 |
| noise_both_snr20 | cur | 20 | 20.000000 | 20.000000 | 0 |
| noise_both_snr20 | vib | 20 | 20.000000 | 20.000000 | 0 |
| noise_both_snr5 | cur | 5 | 5.000000 | 5.000000 | 0 |
| noise_both_snr5 | vib | 5 | 5.000000 | 5.000000 | 0 |
| noise_cur_snr-5 | cur | -5 | -5.000000 | -5.000000 | 0 |
| noise_cur_snr0 | cur | 0 | -0.000000 | 0.000000 | 0 |
| noise_cur_snr10 | cur | 10 | 10.000000 | 10.000000 | 0 |
| noise_cur_snr20 | cur | 20 | 20.000000 | 20.000000 | 0 |
| noise_cur_snr5 | cur | 5 | 5.000000 | 5.000000 | 0 |
| noise_vib_snr-5 | vib | -5 | -5.000000 | -5.000000 | 0 |
| noise_vib_snr0 | vib | 0 | -0.000000 | 0.000000 | 0 |
| noise_vib_snr10 | vib | 10 | 10.000000 | 10.000000 | 0 |
| noise_vib_snr20 | vib | 20 | 20.000000 | 20.000000 | 0 |
| noise_vib_snr5 | vib | 5 | 5.000000 | 5.000000 | 0 |

## Resources (CPU)

```json
{
  "environment": {
    "platform": "Windows-10-10.0.26200-SP0",
    "processor": "Intel64 Family 6 Model 154 Stepping 3, GenuineIntel",
    "python": "3.11.9",
    "torch": "2.15.0+cpu",
    "numpy": "2.4.6",
    "scipy": "1.17.1",
    "sklearn": "1.9.1",
    "cpu_count_logical": 16,
    "cpu_count_physical": 12,
    "cuda_available": false,
    "device": "cpu",
    "torch_threads": 1
  },
  "models": {
    "cnn_vib": {
      "params": 65635,
      "state_dict_bytes": 273167,
      "median_ms": 0.529,
      "p95_ms": 0.749
    },
    "cnn_cur": {
      "params": 66659,
      "state_dict_bytes": 277263,
      "median_ms": 0.667,
      "p95_ms": 1.418
    },
    "fusion_std": {
      "params": 132163,
      "state_dict_bytes": 548423,
      "median_ms": 1.192,
      "p95_ms": 2.621
    },
    "fusion_masked": {
      "params": 132163,
      "state_dict_bytes": 548423,
      "median_ms": 1.294,
      "p95_ms": 2.461
    }
  },
  "bundle": {
    "models_resident": [
      "cnn_cur",
      "cnn_vib",
      "fusion_masked"
    ],
    "files_bytes": 1111437,
    "rss_delta_load_bytes": 831488,
    "process_rss_bytes": 331571200,
    "end_to_end_both_sensors": {
      "median_ms": 2.5668500020401552,
      "p95_ms": 5.234845001541542,
      "p99_ms": 5.932163020479492,
      "mean_ms": 3.075493000156712,
      "n": 500
    },
    "end_to_end_vibration_only": {
      "median_ms": 1.6954999882727861,
      "p95_ms": 3.2140699884621413,
      "p99_ms": 3.711443000647705,
      "mean_ms": 1.8551843997556716,
      "n": 500
    }
  }
}
```

## Figures

![fig_clean_A.png](fig_clean_A.png)
![fig_missing_A.png](fig_missing_A.png)
![fig_noise_A.png](fig_noise_A.png)
![fig_false_alarm_condition_A.png](fig_false_alarm_condition_A.png)
![fig_per_bearing_A.png](fig_per_bearing_A.png)
![fig_confusion_A.png](fig_confusion_A.png)
![fig_coverage_A.png](fig_coverage_A.png)
![fig_ablation_A.png](fig_ablation_A.png)
![fig_resources.png](fig_resources.png)
![fig_clean_B.png](fig_clean_B.png)
![fig_missing_B.png](fig_missing_B.png)
![fig_false_alarm_condition_B.png](fig_false_alarm_condition_B.png)
![fig_per_bearing_B.png](fig_per_bearing_B.png)
![fig_confusion_B.png](fig_confusion_B.png)
![fig_ablation_B.png](fig_ablation_B.png)