"""Paired comparisons between systems on identical test windows.

Unit of analysis: the held-out BEARING (windows of one bearing are strongly correlated).
For each bearing: correct-diagnosis rate averaged over seeds; difference model_a - model_b;
summary = mean difference over bearings, #bearings better / worse / tied (|d| < 0.01), and an
exploratory two-sided Wilcoxon signed-rank p-value (no multiple-comparison correction; with 27
bearings and many comparisons these are descriptive, not confirmatory). The (fold, seed) view gives
the pooled macro-F1 difference per outer-fold unit (18 units per protocol, 3 seeds share bearings,
so they are not independent).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ..evaluation.metrics import metrics_from_confusion

PAIRS = [
    ("fusion_masked", "fusion_std", "masked vs standard fusion (raw)"),
    ("masked_qgate", "fusion_masked", "quality gate on masked fusion"),
    ("sys_no_abstain", "fusion_masked", "validated routing vs masked fusion alone"),
    ("experts_qgate", "masked_qgate", "std fusion + unimodal-expert fallbacks vs masked fusion for every state (both gated)"),
    ("sys_full", "sys_no_abstain", "abstention (system macro-F1; inspection = not correct)"),
    ("fusion_masked", "rf_both", "masked fusion vs RF combined features"),
    ("sys_full", "rf_both", "full system vs RF combined features"),
]
SCENARIOS = ["clean", "vib_missing", "cur_missing", "noise_vib_snr10", "noise_vib_snr0", "noise_cur_snr10",
             "noise_cur_snr0", "noise_both_snr0", "flatline_vib", "flatline_cur", "dropout_vib", "dropout_cur",
             "clip_vib_0.5", "clip_cur_0.5"]


def _cm(df, K):
    cm = np.zeros((K, K + 1), np.int64)
    p = np.where(df["pred"].to_numpy() < 0, K, df["pred"].to_numpy())
    np.add.at(cm, (df["true"].to_numpy(), p), df["count"].to_numpy())
    return cm


def bearing_acc(counts: pd.DataFrame) -> pd.DataFrame:
    c = counts.copy()
    c["correct"] = np.where(c["pred"] == c["true"], c["count"], 0)
    g = c.groupby(["protocol", "model", "scenario", "seed", "bearing_id"])[["correct", "count"]].sum()
    g["acc"] = g["correct"] / g["count"]
    return g["acc"].groupby(["protocol", "model", "scenario", "bearing_id"]).mean().reset_index()


def paired_table(counts: pd.DataFrame, K: int) -> pd.DataFrame:
    ba = bearing_acc(counts)
    unit = {}
    for (p, m, s, f, sd), g in counts.groupby(["protocol", "model", "scenario", "fold", "seed"]):
        unit[(p, m, s, f, sd)] = metrics_from_confusion(_cm(g, K))["macro_f1"]
    rows = []
    for prot in sorted(counts["protocol"].unique()):
        scen = [s for s in SCENARIOS if s in set(counts[counts["protocol"] == prot]["scenario"])]
        for a, b, desc in PAIRS:
            for s in scen:
                A = ba[(ba.protocol == prot) & (ba.model == a) & (ba.scenario == s)].set_index("bearing_id")["acc"]
                B = ba[(ba.protocol == prot) & (ba.model == b) & (ba.scenario == s)].set_index("bearing_id")["acc"]
                common = A.index.intersection(B.index)
                if len(common) == 0:
                    continue
                d = (A[common] - B[common]).to_numpy()
                nz = d[np.abs(d) >= 1e-12]
                p = float(wilcoxon(nz).pvalue) if len(nz) >= 6 else np.nan
                ud = [unit[(prot, a, s, f, sd)] - unit[(prot, b, s, f, sd)]
                      for (pp, m, ss, f, sd) in unit if pp == prot and m == a and ss == s
                      and (prot, b, s, f, sd) in unit]
                rows.append({"protocol": prot, "comparison": desc, "model_a": a, "model_b": b, "scenario": s,
                             "n_bearings": len(d), "mean_bearing_acc_diff": float(d.mean()),
                             "median_bearing_acc_diff": float(np.median(d)),
                             "bearings_a_better": int((d >= 0.01).sum()), "bearings_b_better": int((d <= -0.01).sum()),
                             "wilcoxon_p_exploratory": p, "n_fold_seed_units": len(ud),
                             "mean_unit_macro_f1_diff": float(np.mean(ud)) if ud else np.nan,
                             "units_a_better": int(np.sum(np.array(ud) > 0)) if ud else 0})
    return pd.DataFrame(rows)
