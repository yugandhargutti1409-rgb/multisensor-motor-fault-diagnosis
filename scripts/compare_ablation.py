"""Matched checkpoint-selection ablation: standard vs masked fusion (FOLLOW-UP, EXPLORATORY).

Compares, on protocol A and the clean / vibration-missing / current-missing scenarios:
  fusion_std (original)  selected on clean validation macro-F1          (artifacts/runs/full)
  fusion_std (matched)   retrained, selected on mean val macro-F1 over
                         both / vibration-only / current-only           (artifacts/runs/ablation_matched_selection)
  fusion_masked          reused checkpoint, same three-state objective  (re-evaluated in the ablation run;
                         its counts are checked to be identical to the original run)

Everything is computed from the saved per-window confusion counts. Nothing is tuned here.
Outputs (reports/ablation_matched_selection/):
  ablation_pooled.csv, ablation_paired.csv, ablation_per_fold.csv, ablation_per_bearing.csv,
  ablation_checks.json, ablation_comparison.md
usage: python scripts/compare_ablation.py [--orig artifacts/runs/full] [--abl artifacts/runs/ablation_matched_selection]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from motor_fault.evaluation.metrics import metrics_from_confusion
from motor_fault.reporting.paired import bearing_acc
from motor_fault.reporting.report import _cm, load_counts
from motor_fault.training.neural import selection_states

K = 3
SCEN = ["clean", "vib_missing", "cur_missing"]
VARIANTS = {"std_original": ("orig", "fusion_std"), "std_matched": ("abl", "fusion_std"),
            "masked": ("abl", "fusion_masked")}
PAIRS = [("masked", "std_original", "masked vs standard, ORIGINAL selection (confounded)"),
         ("masked", "std_matched", "masked vs standard, MATCHED three-state selection"),
         ("std_matched", "std_original", "standard fusion: matched vs original selection")]


def _sel(c: pd.DataFrame) -> pd.DataFrame:
    return c[(c["protocol"] == "A") & c["scenario"].isin(SCEN) & c["model"].isin(["fusion_std", "fusion_masked"])]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="artifacts/runs/full")
    ap.add_argument("--abl", default="artifacts/runs/ablation_matched_selection")
    ap.add_argument("--out", default="reports/ablation_matched_selection")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = {"orig": _sel(load_counts(Path(a.orig))), "abl": _sel(load_counts(Path(a.abl)))}
    checks = {}

    # --- check 1: reused fusion_masked re-evaluated in the ablation run gives identical counts
    key = ["bearing_id", "condition_id", "true", "pred", "scenario", "fold", "seed"]
    mo = src["orig"][src["orig"]["model"] == "fusion_masked"].groupby(key)["count"].sum()
    ma = src["abl"][src["abl"]["model"] == "fusion_masked"].groupby(key)["count"].sum()
    checks["fusion_masked_counts_identical_to_original_run"] = bool(mo.sort_index().equals(ma.sort_index()))
    checks["n_fold_seed_units"] = {k: int(v.groupby(["fold", "seed"]).ngroups) for k, v in src.items()}

    # --- check 2: selection objective actually recorded / implied for every unit
    sel = []
    for ti in sorted(Path(a.abl).glob("protocol_A/fold_*/seed_*/train_info.json")):
        d = json.loads(ti.read_text())
        f, s = ti.parent.parent.name, ti.parent.name
        sel.append({"unit": f"{f}/{s}", "fusion_std_rule": d["fusion_std"].get("checkpoint_selection"),
                    "fusion_std_states": d["fusion_std"].get("selection_states"),
                    "fusion_std_best_val_score": d["fusion_std"].get("best_val_score"),
                    "fusion_masked_states_recorded": d["fusion_masked"].get("selection_states")})
    three = ["both", "vib_only", "cur_only"]
    checks["selection"] = {
        "fusion_std_units_with_three_state_objective": sum(r["fusion_std_states"] == three for r in sel),
        "n_units": len(sel),
        "fusion_masked_original_rule_states": selection_states("fusion_masked", "default"),
        "fusion_masked_ablation_rule_states": selection_states("fusion_masked", "all_states"),
        "fusion_std_ablation_rule_states": selection_states("fusion_std", "all_states"),
        "per_unit": sel}

    # --- pooled metrics (per seed over all folds, then mean over seeds; same as the study's report)
    rows, unit_rows = [], []
    for name, (run, model) in VARIANTS.items():
        c = src[run][src[run]["model"] == model]
        for sc in SCEN:
            g = c[c["scenario"] == sc]
            per_seed = [metrics_from_confusion(_cm(gs, K)) for _, gs in g.groupby("seed")]
            for (f, s), gu in g.groupby(["fold", "seed"]):
                unit_rows.append({"variant": name, "scenario": sc, "fold": f, "seed": s,
                                  "macro_f1": metrics_from_confusion(_cm(gu, K))["macro_f1"]})
            rows.append({"variant": name, "scenario": sc, "n_seeds": len(per_seed),
                         "macro_f1": np.mean([m["macro_f1"] for m in per_seed]),
                         "macro_f1_seed_sd": np.std([m["macro_f1"] for m in per_seed]),
                         "fault_recall": np.mean([m["fault_recall"] for m in per_seed]),
                         "healthy_false_alarm_rate": np.mean([m["healthy_false_alarm_rate"] for m in per_seed])})
    pooled = pd.DataFrame(rows)
    units = pd.DataFrame(unit_rows)
    fold = units.groupby(["variant", "scenario", "fold"])["macro_f1"].mean().reset_index()  # seeds within fold
    bf = fold.groupby(["variant", "scenario"])["macro_f1"].agg(fold_mean="mean", between_fold_sd=lambda x: x.std(ddof=1),
                                                               n_folds="count").reset_index()
    pooled = pooled.merge(bf, on=["variant", "scenario"])
    pooled.to_csv(out / "ablation_pooled.csv", index=False)
    fold.to_csv(out / "ablation_per_fold.csv", index=False)

    # --- paired comparisons: per bearing (accuracy, seed-averaged) and per fold (macro-F1, seed-averaged)
    ba_parts = []
    for name, (run, model) in VARIANTS.items():
        b = bearing_acc(src[run][src[run]["model"] == model])
        b["variant"] = name
        ba_parts.append(b)
    ba = pd.concat(ba_parts)
    ba.to_csv(out / "ablation_per_bearing.csv", index=False)
    prs = []
    for va, vb, desc in PAIRS:
        for sc in SCEN:
            A = ba[(ba.variant == va) & (ba.scenario == sc)].set_index("bearing_id")["acc"]
            B = ba[(ba.variant == vb) & (ba.scenario == sc)].set_index("bearing_id")["acc"]
            cm = A.index.intersection(B.index)
            d = (A[cm] - B[cm]).to_numpy()
            nz = d[np.abs(d) >= 1e-12]
            FA = fold[(fold.variant == va) & (fold.scenario == sc)].set_index("fold")["macro_f1"]
            FB = fold[(fold.variant == vb) & (fold.scenario == sc)].set_index("fold")["macro_f1"]
            fd = (FA - FB).dropna()
            prs.append({"comparison": desc, "a": va, "b": vb, "scenario": sc,
                        "pooled_macro_f1_diff": float(pooled.query("variant==@va and scenario==@sc")["macro_f1"].iloc[0]
                                                      - pooled.query("variant==@vb and scenario==@sc")["macro_f1"].iloc[0]),
                        "pooled_fault_recall_diff": float(pooled.query("variant==@va and scenario==@sc")["fault_recall"].iloc[0]
                                                          - pooled.query("variant==@vb and scenario==@sc")["fault_recall"].iloc[0]),
                        "n_bearings": len(d), "mean_bearing_acc_diff": float(d.mean()),
                        "median_bearing_acc_diff": float(np.median(d)),
                        "bearings_a_better": int((d >= 0.01).sum()), "bearings_b_better": int((d <= -0.01).sum()),
                        "wilcoxon_p_exploratory": float(wilcoxon(nz).pvalue) if len(nz) >= 6 else np.nan,
                        "n_folds": len(fd), "mean_fold_macro_f1_diff": float(fd.mean()),
                        "between_fold_sd_of_diff": float(fd.std(ddof=1)), "folds_a_better": int((fd > 0).sum()),
                        "fold_diffs": ";".join(f"f{int(k)}:{v:+.3f}" for k, v in fd.items())})
    paired = pd.DataFrame(prs)
    paired.to_csv(out / "ablation_paired.csv", index=False)
    (out / "ablation_checks.json").write_text(json.dumps(checks, indent=2, default=str))

    # --- markdown
    lab = {"std_original": "standard fusion, original selection (clean val)",
           "std_matched": "standard fusion, matched selection (3-state val)",
           "masked": "masked fusion (3-state val; reused checkpoint)"}
    L = ["# Matched checkpoint-selection ablation (protocol A) - follow-up, exploratory", "",
         "Follow-up experiment run AFTER the original test results had been examined; not pre-registered. "
         "Configuration frozen before running (`artifacts/ablation_matched_selection_freeze/`). No setting was "
         "tuned on test outcomes. Missing-sensor inputs are SIMULATED disturbances (the channel is withheld).", "",
         f"- reused fusion_masked counts identical to the original run: **{checks['fusion_masked_counts_identical_to_original_run']}**",
         f"- fusion_std units selected on the three-state objective: **{checks['selection']['fusion_std_units_with_three_state_objective']} / {checks['selection']['n_units']}**",
         f"- fold-seed units: {checks['n_fold_seed_units']}", "",
         "## Pooled results (mean over 3 seeds; between-fold SD = SD over 6 fold means, seeds averaged within fold)", "",
         "| scenario | model | macro-F1 | between-fold SD | fault recall | healthy false-alarm rate |", "|---|---|---|---|---|---|"]
    for sc in SCEN:
        for v in VARIANTS:
            r = pooled.query("variant==@v and scenario==@sc").iloc[0]
            L.append(f"| {sc} | {lab[v]} | {r.macro_f1:.3f} | {r.between_fold_sd:.3f} | {r.fault_recall:.3f} | {r.healthy_false_alarm_rate:.3f} |")
    L += ["", "## Paired differences (a - b)", "",
          "Per-bearing: correct-window rate averaged over seeds, one value per held-out bearing; Wilcoxon p is exploratory "
          "(uncorrected). Per-fold: fold-mean macro-F1 (seeds averaged within fold), 6 folds.", "",
          "| comparison | scenario | pooled macro-F1 diff | pooled fault-recall diff | mean bearing diff | bearings a / b better | Wilcoxon p | mean fold diff (between-fold SD) | folds a better |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in paired.itertuples():
        L.append(f"| {r.comparison} | {r.scenario} | {r.pooled_macro_f1_diff:+.3f} | {r.pooled_fault_recall_diff:+.3f} | "
                 f"{r.mean_bearing_acc_diff:+.3f} | {r.bearings_a_better} / {r.bearings_b_better} (of {r.n_bearings}) | "
                 f"{r.wilcoxon_p_exploratory:.3f} | {r.mean_fold_macro_f1_diff:+.3f} ({r.between_fold_sd_of_diff:.3f}) | {r.folds_a_better} / {r.n_folds} |")
    (out / "ablation_comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
