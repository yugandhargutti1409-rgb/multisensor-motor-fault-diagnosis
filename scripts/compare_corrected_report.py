"""Before/after comparison of the ORIGINAL report tables and the CORRECTED ones.

Both are generated from the same saved confusion counts (artifacts/runs/full/**/counts.csv.gz);
nothing was retrained or re-evaluated. Writes reports/full_corrected/changes_vs_original.{csv,md}.

usage: python scripts/compare_corrected_report.py [--orig reports/full] [--new reports/full_corrected]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["protocol", "model", "scenario"]
# metric -> column in original, column in corrected (renamed quantities are compared under their meaning)
PAIRS = {
    "macro_f1": ("macro_f1", "macro_f1"),
    "accepted_macro_f1": ("accepted_macro_f1", "accepted_macro_f1"),
    "coverage": ("coverage", "coverage"),
    "healthy_false_alarm_rate": ("healthy_false_alarm_rate", "healthy_false_alarm_rate"),
    "fault_recall": ("fault_recall", "fault_recall"),
    "bearing_balanced_recall": ("bearing_balanced_recall", "bearing_balanced_recall"),
    "variability: original 'fold SD' vs fold-seed unit SD (same quantity, renamed)": ("fold_macro_f1_sd", "fold_seed_unit_macro_f1_sd"),
    "variability: original 'fold SD' vs genuine between-fold SD": ("fold_macro_f1_sd", "between_fold_macro_f1_sd"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="reports/full")
    ap.add_argument("--new", default="reports/full_corrected")
    a = ap.parse_args()
    o = pd.read_csv(Path(a.orig) / "metrics_pooled.csv")
    n = pd.read_csv(Path(a.new) / "metrics_pooled.csv")
    m = o.merge(n, on=KEYS, suffixes=("_orig", "_new"))
    assert len(m) == len(o) == len(n), "row sets differ"
    rows, summary = [], []
    for label, (co, cn) in PAIRS.items():
        vo = m[co + "_orig"] if co + "_orig" in m else m[co]
        vn = m[cn + "_new"] if cn + "_new" in m else m[cn]
        both_nan = vo.isna() & vn.isna()
        changed = ~both_nan & ~np.isclose(vo.fillna(-9), vn.fillna(-9), atol=1e-12, rtol=0)
        summary.append({"quantity": label, "rows_compared": len(m), "rows_changed": int(changed.sum()),
                        "max_abs_change": float(np.nanmax(np.abs(vo[changed] - vn[changed]))) if changed.any() else 0.0})
        for i in np.flatnonzero(changed):
            rows.append({**{k: m.iloc[i][k] for k in KEYS}, "quantity": label,
                         "original": vo.iloc[i], "corrected": vn.iloc[i], "difference": vn.iloc[i] - vo.iloc[i]})
    ch = pd.DataFrame(rows)
    out = Path(a.new)
    ch.to_csv(out / "changes_vs_original.csv", index=False)
    S = pd.DataFrame(summary)
    S.to_csv(out / "changes_summary.csv", index=False)
    L = ["# Corrected vs original report: what changed", "",
         f"Both generated from the same saved confusion counts. Original: `{a.orig}` (kept unchanged). "
         f"Corrected: `{a.new}`. No model was retrained and no test data were re-evaluated.", "",
         "| quantity | rows compared | rows changed | max abs change |", "|---|---|---|---|"]
    for r in S.itertuples():
        L.append(f"| {r.quantity} | {r.rows_compared} | {r.rows_changed} | {r.max_abs_change:.4f} |")
    L += ["", "Rows (protocol, model, scenario) with a changed value of accepted macro-F1 or macro-F1:", ""]
    sub = ch[ch["quantity"].isin(["macro_f1", "accepted_macro_f1"])] if len(ch) else ch
    if len(sub):
        L += ["| protocol | model | scenario | quantity | original | corrected |", "|---|---|---|---|---|---|"]
        for r in sub.sort_values(KEYS).itertuples():
            L.append(f"| {r.protocol} | {r.model} | {r.scenario} | {r.quantity} | {r.original:.4f} | {r.corrected:.4f} |")
    else:
        L.append("none")
    key = ch[(ch["scenario"].isin(["clean", "vib_missing", "cur_missing"]))
             & ch["quantity"].str.startswith("variability: original 'fold SD' vs genuine")] if len(ch) else ch
    if len(key):
        L += ["", "Variability, clean / missing-sensor scenarios (original 'fold SD' -> genuine between-fold SD):", "",
              "| protocol | model | scenario | original 'fold SD' | between-fold SD |", "|---|---|---|---|---|"]
        for r in key.sort_values(KEYS).itertuples():
            L.append(f"| {r.protocol} | {r.model} | {r.scenario} | {r.original:.3f} | {r.corrected:.3f} |")
    (out / "changes_vs_original.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
