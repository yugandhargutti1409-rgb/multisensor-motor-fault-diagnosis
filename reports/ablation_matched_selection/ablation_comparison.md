# Matched checkpoint-selection ablation (protocol A) - follow-up, exploratory

Follow-up experiment run AFTER the original test results had been examined; not pre-registered. Configuration frozen before running (`artifacts/ablation_matched_selection_freeze/`). No setting was tuned on test outcomes. Missing-sensor inputs are SIMULATED disturbances (the channel is withheld).

- reused fusion_masked counts identical to the original run: **True**
- fusion_std units selected on the three-state objective: **18 / 18**
- fold-seed units: {'orig': 18, 'abl': 18}

## Pooled results (mean over 3 seeds; between-fold SD = SD over 6 fold means, seeds averaged within fold)

| scenario | model | macro-F1 | between-fold SD | fault recall | healthy false-alarm rate |
|---|---|---|---|---|---|
| clean | standard fusion, original selection (clean val) | 0.588 | 0.107 | 0.850 | 0.287 |
| clean | standard fusion, matched selection (3-state val) | 0.593 | 0.108 | 0.855 | 0.276 |
| clean | masked fusion (3-state val; reused checkpoint) | 0.627 | 0.132 | 0.865 | 0.220 |
| vib_missing | standard fusion, original selection (clean val) | 0.386 | 0.148 | 0.758 | 0.633 |
| vib_missing | standard fusion, matched selection (3-state val) | 0.398 | 0.148 | 0.801 | 0.680 |
| vib_missing | masked fusion (3-state val; reused checkpoint) | 0.438 | 0.055 | 0.760 | 0.680 |
| cur_missing | standard fusion, original selection (clean val) | 0.585 | 0.145 | 0.868 | 0.281 |
| cur_missing | standard fusion, matched selection (3-state val) | 0.591 | 0.154 | 0.863 | 0.277 |
| cur_missing | masked fusion (3-state val; reused checkpoint) | 0.645 | 0.175 | 0.890 | 0.202 |

## Paired differences (a - b)

Per-bearing: correct-window rate averaged over seeds, one value per held-out bearing; Wilcoxon p is exploratory (uncorrected). Per-fold: fold-mean macro-F1 (seeds averaged within fold), 6 folds.

| comparison | scenario | pooled macro-F1 diff | pooled fault-recall diff | mean bearing diff | bearings a / b better | Wilcoxon p | mean fold diff (between-fold SD) | folds a better |
|---|---|---|---|---|---|---|---|---|
| masked vs standard, ORIGINAL selection (confounded) | clean | +0.039 | +0.015 | +0.038 | 13 / 10 (of 27) | 0.252 | +0.027 (0.034) | 6 / 6 |
| masked vs standard, ORIGINAL selection (confounded) | vib_missing | +0.052 | +0.002 | +0.045 | 13 / 11 (of 27) | 0.353 | +0.017 (0.118) | 5 / 6 |
| masked vs standard, ORIGINAL selection (confounded) | cur_missing | +0.060 | +0.023 | +0.057 | 15 / 6 (of 27) | 0.026 | +0.043 (0.053) | 5 / 6 |
| masked vs standard, MATCHED three-state selection | clean | +0.035 | +0.010 | +0.033 | 13 / 9 (of 27) | 0.325 | +0.029 (0.028) | 6 / 6 |
| masked vs standard, MATCHED three-state selection | vib_missing | +0.041 | -0.041 | +0.033 | 13 / 11 (of 27) | 0.532 | +0.007 (0.113) | 5 / 6 |
| masked vs standard, MATCHED three-state selection | cur_missing | +0.054 | +0.027 | +0.049 | 14 / 7 (of 27) | 0.039 | +0.043 (0.023) | 6 / 6 |
| standard fusion: matched vs original selection | clean | +0.005 | +0.005 | +0.005 | 10 / 6 (of 27) | 0.517 | -0.002 (0.014) | 2 / 6 |
| standard fusion: matched vs original selection | vib_missing | +0.012 | +0.043 | +0.012 | 9 / 4 (of 27) | 0.252 | +0.009 (0.019) | 3 / 6 |
| standard fusion: matched vs original selection | cur_missing | +0.006 | -0.005 | +0.008 | 9 / 5 (of 27) | 0.609 | -0.000 (0.041) | 1 / 6 |
