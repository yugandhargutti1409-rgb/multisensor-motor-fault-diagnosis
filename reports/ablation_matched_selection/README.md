# Matched checkpoint-selection ablation — protocol A (follow-up, exploratory)

**Status:** run 2026-11-30, 18 / 18 fold-seed units (6 outer folds x 3 seeds), exit code 0.
This is a follow-up experiment designed and run AFTER the original test results had been examined. It is
not pre-registered; nothing was tuned on test outcomes; the configuration was frozen before running.

- Config: `configs/ablation_matched_selection.yaml` (fingerprint `d8d9eb555dffab5d`; frozen copy, SHA-256 and
  freeze time in `artifacts/ablation_matched_selection_freeze/`). `checkpoint_selection: all_states`:
  standard AND masked fusion both keep the epoch with the best MEAN validation macro-F1 over
  both-sensors / vibration-only / current-only. Same data, cache, splits, seeds and training budget as
  `configs/full.yaml` (checked by the seeding script and `tests/test_selection_rules.py`).
- Run: `artifacts/runs/ablation_matched_selection/`. Only `fusion_std` was retrained (18 checkpoints).
  `cnn_vib`, `cnn_cur`, `fusion_masked` (54 checkpoints) and the RF models were copied from
  `artifacts/runs/full`; SHA-256 identical to source before AND after the run
  (`artifacts/ablation_matched_selection_freeze/reused_checkpoint_hashes.json`, provenance
  `artifacts/runs/ablation_matched_selection/reused_from.json`).
- Selection objective verified: all 18 retrained `fusion_std` record `selection_states = [both, vib_only, cur_only]`
  (`ablation_checks.json`); `fusion_masked` used the same three states in the original study (default rule).
- Re-evaluating the reused `fusion_masked` in this run reproduced the original study's confusion counts exactly.
- Training-trajectory check (`fusion_std_trajectory_comparison.json` in the freeze folder): in 14 / 18 units
  the retrained standard fusion followed a bitwise-identical trajectory to the original (only the chosen
  epoch can differ); in 4 units (fold 0 all seeds, fold 1 seed 0) losses differ by up to 0.023, consistent
  with the documented thread-count change in the original run. The selected epoch changed in 7 / 18 units.
- Missing-sensor inputs are SIMULATED disturbances (channel withheld at test time).

Files: `ablation_comparison.md` (main result), `ablation_pooled.csv`, `ablation_paired.csv`,
`ablation_per_fold.csv`, `ablation_per_bearing.csv`, `ablation_checks.json`. The generic study report of this
run (`results.md`, `metrics_*.csv`, figures) is also here; its `sys_*`, `std_qgate` and `experts_qgate` rows
use the retrained standard fusion inside the routing/fallback policy and are NOT the original study's system.

Commands:
    python scripts/seed_ablation_run.py --config configs/ablation_matched_selection.yaml --source artifacts/runs/full
    MOTOR_FAULT_THREADS=7 python -m motor_fault run --config configs/ablation_matched_selection.yaml
    python -m motor_fault report --config configs/ablation_matched_selection.yaml --out reports/ablation_matched_selection
    python scripts/compare_ablation.py
