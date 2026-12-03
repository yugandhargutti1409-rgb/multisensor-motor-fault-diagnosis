"""Aggregate saved evaluation outputs into tables (CSV/JSON/Markdown) and figures (PNG).

Every number in the generated report comes from counts.csv.gz / confidence.npz /
quality_by_scenario.csv / benchmark.json files saved by the evaluation stage.
Aggregation levels:
  pooled     : confusion counts summed over all held-out test windows of all folds, per seed;
               then mean (and SD) across seeds. The seed SD is NOT bearing variability: every
               seed is evaluated on the same held-out bearings.
  per fold   : between-fold SD = sample SD (ddof=1) across the outer folds of the per-fold metric
               after averaging each fold over its seeds (seeds of one fold share the same test
               bearings and are therefore not independent observations).
               fold-seed unit SD = population SD (ddof=0) over all (fold, seed) units pooled; this is
               the quantity the original report labelled "fold SD"; kept under its accurate name.
  decision cost: mean per-window cost with the frozen policy weights from the run's config
               snapshot (`policy.cost_*`), see evaluation/metrics.py. Assumed weights only.
  per bearing: correct-diagnosis rate per held-out bearing (each bearing has one class);
               bearing-balanced recall = mean over classes of mean over bearings;
               95% interval from a within-class bearing-level (cluster) bootstrap
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..evaluation.metrics import (bearing_balanced_recall, cluster_bootstrap_ci, confusion,  # noqa: E402
                                  decision_cost_from_confusion, metrics_from_confusion)

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
MODEL_ORDER = ["rf_vib", "rf_cur", "rf_both", "cnn_vib", "cnn_cur", "fusion_std", "fusion_masked",
               "fusion_masked_noiseaug", "std_qgate", "masked_qgate", "experts_qgate", "sys_no_abstain", "sys_full"]
MODEL_LABEL = {"rf_vib": "RF vib", "rf_cur": "RF cur", "rf_both": "RF combined", "cnn_vib": "CNN vib",
               "cnn_cur": "CNN cur", "fusion_std": "Std fusion", "fusion_masked": "Masked fusion",
               "fusion_masked_noiseaug": "Masked fusion + noise aug",
               "std_qgate": "Std fusion + quality gate", "masked_qgate": "Masked fusion + quality gate",
               "experts_qgate": "Unimodal experts + quality gate", "sys_no_abstain": "Routing (no abstention)",
               "sys_full": "Full system (routing + abstention)"}
CORE = ["rf_both", "cnn_vib", "cnn_cur", "fusion_std", "fusion_masked", "sys_full"]


def _style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def load_counts(run_dir: Path) -> pd.DataFrame:
    files = sorted(Path(run_dir).glob("protocol_*/fold_*/seed_*/counts.csv.gz"))
    if not files:
        raise FileNotFoundError(f"no evaluation outputs under {run_dir}; run `python -m motor_fault evaluate` first")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def _cm(df: pd.DataFrame, K: int) -> np.ndarray:
    cm = np.zeros((K, K + 1), np.int64)
    p = np.where(df["pred"].to_numpy() < 0, K, df["pred"].to_numpy())
    np.add.at(cm, (df["true"].to_numpy(), p), df["count"].to_numpy())
    return cm


def summarize(counts: pd.DataFrame, K: int, bearing_label: dict, cost_cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    keys = ["protocol", "model", "scenario", "kind", "target", "severity"]
    counts = counts.copy()
    counts["severity"] = counts["severity"].fillna(-999)
    pooled_rows, fold_rows, bear_rows, cond_rows = [], [], [], []
    for k, g in counts.groupby(keys, sort=False):
        base = dict(zip(keys, k))
        per_seed = []
        for s, gs in g.groupby("seed"):
            cm_s = _cm(gs, K)
            m = metrics_from_confusion(cm_s)
            if cost_cfg is not None:
                m["decision_cost"] = decision_cost_from_confusion(cm_s, cost_cfg)
            per_seed.append(m)
        agg = {"n_seeds": len(per_seed)}
        for f in per_seed[0]:
            vals = np.array([d[f] for d in per_seed], dtype=float)
            agg[f] = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else np.nan
            agg[f + "_seed_sd"] = float(np.nanstd(vals)) if len(vals) > 1 else np.nan
        pooled_rows.append({**base, **agg})
        units = {fs: metrics_from_confusion(_cm(gf, K))["macro_f1"] for fs, gf in g.groupby(["fold", "seed"])}
        fm = list(units.values())
        per_fold = pd.Series(fm, index=[fs[0] for fs in units]).groupby(level=0).mean()  # seeds averaged within fold
        fold_rows.append({**base, "fold_seed_unit_macro_f1_mean": float(np.mean(fm)),
                          "fold_seed_unit_macro_f1_sd": float(np.std(fm)), "n_fold_seed_units": len(fm),
                          "fold_mean_macro_f1": float(per_fold.mean()),
                          "between_fold_macro_f1_sd": float(per_fold.std(ddof=1)) if len(per_fold) > 1 else np.nan,
                          "n_folds": int(len(per_fold))})
        acc = {}
        for b, gb in g.groupby("bearing_id"):
            per = [np.trace(_cm(x, K)[:, :K]) / _cm(x, K).sum() for _, x in gb.groupby("seed")]
            acc[b] = float(np.mean(per))
            bear_rows.append({**base, "bearing_id": b, "label": bearing_label[b], "accuracy": acc[b],
                              "inspect_rate": float(np.mean([_cm(x, K)[:, K].sum() / _cm(x, K).sum() for _, x in gb.groupby("seed")]))})
        lo, hi = cluster_bootstrap_ci(acc, bearing_label)
        pooled_rows[-1].update({"bearing_balanced_recall": bearing_balanced_recall(acc, bearing_label),
                                "bbr_ci_lo": lo, "bbr_ci_hi": hi, "n_test_bearings": len(acc)})
        for c, gc in g.groupby("condition_id"):
            mc = [metrics_from_confusion(_cm(x, K)) for _, x in gc.groupby("seed")]
            cond_rows.append({**base, "condition_id": c,
                              **{f: float(np.nanmean([d[f] for d in mc])) for f in
                                 ("macro_f1", "healthy_false_alarm_rate", "fault_recall", "inspection_rate", "n_healthy")}})
    pooled = pd.DataFrame(pooled_rows).merge(pd.DataFrame(fold_rows), on=keys)
    for d in (pooled,):
        d["severity"] = d["severity"].replace(-999, np.nan)
    bear = pd.DataFrame(bear_rows)
    cond = pd.DataFrame(cond_rows)
    for d in (bear, cond):
        d["severity"] = d["severity"].replace(-999, np.nan)
    # robustness relative to the same model's clean performance (same protocol)
    clean = pooled[pooled["scenario"] == "clean"].set_index(["protocol", "model"])["macro_f1"]
    pooled["clean_macro_f1"] = [clean.get((p, m), np.nan) for p, m in zip(pooled["protocol"], pooled["model"])]
    pooled["relative_macro_f1"] = pooled["macro_f1"] / pooled["clean_macro_f1"]
    return {"pooled": pooled, "per_bearing": bear, "per_condition": cond}


def coverage_curves(run_dir: Path, scenarios=("clean",), protocol="A") -> pd.DataFrame:
    rows = []
    files = sorted(Path(run_dir).glob(f"protocol_{protocol}/fold_*/seed_*/confidence.npz"))
    data = {s: {"conf": [], "pred": [], "y": []} for s in scenarios}
    for f in files:
        z = np.load(f)
        for s in scenarios:
            if f"{s}__conf" in z:
                data[s]["conf"].append(z[f"{s}__conf"])
                data[s]["pred"].append(z[f"{s}__pred_noabst"])
                data[s]["y"].append(z[f"{s}__y"])
    for s, d in data.items():
        if not d["conf"]:
            continue
        conf, pred, y = (np.concatenate(d[k]) for k in ("conf", "pred", "y"))
        conf = np.nan_to_num(conf, nan=-1.0)
        for t in np.linspace(0, 1, 41):
            acc = (conf >= t) & (pred >= 0)
            cov = acc.mean()
            err = float((pred[acc] != y[acc]).mean()) if acc.any() else np.nan
            rows.append({"scenario": s, "threshold": t, "coverage": cov, "accepted_error": err})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- figures
def _bar(ax, labels, vals, errs=None, color=SERIES[0]):
    x = np.arange(len(labels))
    ax.bar(x, vals, width=0.6, color=color, yerr=errs, error_kw={"ecolor": INK2, "lw": 1, "capsize": 2},
           edgecolor=SURF, linewidth=2)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    for xi, v in zip(x, vals):
        if np.isfinite(v):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK)


def make_figures(S: dict, cov: pd.DataFrame, bench: dict | None, class_names, out: Path, protocol="A"):
    out.mkdir(parents=True, exist_ok=True)
    P = S["pooled"]
    P = P[P["protocol"] == protocol]
    models = [m for m in MODEL_ORDER if m in set(P["model"])]
    lab = [MODEL_LABEL[m] for m in models]
    files = []

    def save(fig, name):
        fig.patch.set_facecolor(SURF)
        fig.tight_layout()
        fig.savefig(out / name, dpi=140)
        plt.close(fig)
        files.append(name)

    # 1 clean performance
    c = P[P["scenario"] == "clean"].set_index("model").reindex(models)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    _style(ax)
    _bar(ax, lab, c["macro_f1"].values, c["between_fold_macro_f1_sd"].values)
    ax.set_ylabel("Macro-F1 (pooled; bars = between-fold SD,\nseeds averaged within fold)", color=INK2, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Clean held-out bearings, protocol {protocol}", color=INK, fontsize=10, loc="left")
    save(fig, f"fig_clean_{protocol}.png")

    # 2 missing modality
    fig, ax = plt.subplots(figsize=(9, 3.8))
    _style(ax)
    scen = ["clean", "vib_missing", "cur_missing"]
    w = 0.26
    x = np.arange(len(models))
    for i, s in enumerate(scen):
        d = P[P["scenario"] == s].set_index("model").reindex(models)
        ax.bar(x + (i - 1) * w, d["macro_f1"].fillna(0).values, width=w, color=SERIES[i], label=s,
               edgecolor=SURF, linewidth=1.5)
    ax.set_xticks(x, lab, rotation=30, ha="right")
    ax.set_ylabel("System macro-F1 (inspection = not correct)", color=INK2, fontsize=8)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    ax.set_ylim(0, 1.1)
    ax.set_title("Known sensor unavailability", color=INK, fontsize=10, loc="left")
    save(fig, f"fig_missing_{protocol}.png")

    # 3 noise severity
    nz = P[P["kind"] == "noise"]
    if len(nz):
        sel = [m for m in ["rf_both", "fusion_std", "fusion_masked", "masked_qgate", "sys_no_abstain", "sys_full"] if m in models]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
        for ax, t in zip(axes, ("vib", "cur", "both")):
            _style(ax)
            for i, m in enumerate(sel):
                d = nz[(nz["target"] == t) & (nz["model"] == m)].sort_values("severity", ascending=False)
                cl = P[(P["scenario"] == "clean") & (P["model"] == m)]["macro_f1"]
                xs = ["clean"] + [f"{s:g}" for s in d["severity"]]
                ys = list(cl.values[:1]) + list(d["macro_f1"])
                ax.plot(range(len(xs)), ys, marker="o", ms=4, lw=2, color=SERIES[i], label=MODEL_LABEL[m],
                        ls="--" if "qgate" in m else "-")
                ax.set_xticks(range(len(xs)), xs)
            ax.set_title(f"noise on {t}", color=INK, fontsize=9, loc="left")
            ax.set_xlabel("SNR (dB)", color=INK2, fontsize=8)
        axes[0].set_ylabel("System macro-F1", color=INK2, fontsize=8)
        axes[0].set_ylim(0, 1.05)
        axes[-1].legend(frameon=False, fontsize=7, loc="lower left")
        save(fig, f"fig_noise_{protocol}.png")

    # 4 false alarm by condition (clean)
    C = S["per_condition"]
    C = C[(C["protocol"] == protocol) & (C["scenario"] == "clean")]
    if len(C):
        conds = sorted(C["condition_id"].unique())
        sel = [m for m in CORE if m in models]
        fig, ax = plt.subplots(figsize=(9, 3.4))
        _style(ax)
        w = 0.8 / len(conds)
        x = np.arange(len(sel))
        for i, cnd in enumerate(conds):
            d = C[C["condition_id"] == cnd].set_index("model").reindex(sel)
            ax.bar(x + (i - (len(conds) - 1) / 2) * w, d["healthy_false_alarm_rate"].values, width=w,
                   color=SERIES[i], label=cnd, edgecolor=SURF, linewidth=1)
        ax.set_xticks(x, [MODEL_LABEL[m] for m in sel], rotation=20, ha="right")
        ax.set_ylabel("Healthy false-alarm rate\n(healthy windows predicted faulty / all healthy)", color=INK2, fontsize=8)
        ax.legend(frameon=False, fontsize=7, ncol=4)
        ax.set_title("False alarms by operating condition (clean)", color=INK, fontsize=10, loc="left")
        save(fig, f"fig_false_alarm_condition_{protocol}.png")

    # 5 per-bearing heatmap (clean)
    B = S["per_bearing"]
    B = B[(B["protocol"] == protocol) & (B["scenario"] == "clean")]
    if len(B):
        sel = [m for m in CORE if m in models]
        piv = B.pivot_table(index="bearing_id", columns="model", values="accuracy").reindex(columns=sel)
        labs = B.drop_duplicates("bearing_id").set_index("bearing_id")["label"]
        piv = piv.loc[sorted(piv.index, key=lambda b: (labs[b], b))]
        fig, ax = plt.subplots(figsize=(6.5, max(3, 0.22 * len(piv))))
        im = ax.imshow(piv.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_yticks(range(len(piv)), [f"{b} ({class_names[labs[b]]})" for b in piv.index], fontsize=7)
        ax.set_xticks(range(len(sel)), [MODEL_LABEL[m] for m in sel], rotation=30, ha="right", fontsize=7)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v > 0.6 else INK)
        fig.colorbar(im, ax=ax, fraction=0.03, label="correct-diagnosis rate")
        ax.set_title("Per held-out bearing (clean)", color=INK, fontsize=10, loc="left")
        save(fig, f"fig_per_bearing_{protocol}.png")

    # 6 confusion matrices (clean, pooled over seeds)
    if "cms" in S:
        sel = [m for m in ["rf_both", "fusion_std", "fusion_masked", "sys_full"] if m in S["cms"]]
        fig, axes = plt.subplots(1, len(sel), figsize=(3.2 * len(sel), 3.2))
        axes = np.atleast_1d(axes)
        for ax, m in zip(axes, sel):
            cm = S["cms"][m]
            rown = cm / cm.sum(1, keepdims=True)
            ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7,
                            color="white" if rown[i, j] > 0.6 else INK)
            ax.set_xticks(range(cm.shape[1]), list(class_names) + ["inspect"], rotation=30, fontsize=7)
            ax.set_yticks(range(cm.shape[0]), class_names, fontsize=7)
            ax.set_title(MODEL_LABEL[m], fontsize=8, color=INK)
        save(fig, f"fig_confusion_{protocol}.png")

    # 7 coverage vs accepted error
    if cov is not None and len(cov):
        fig, ax = plt.subplots(figsize=(5, 3.6))
        _style(ax)
        for i, (s, d) in enumerate(cov.groupby("scenario", sort=False)):
            ax.plot(d["coverage"], d["accepted_error"], lw=2, color=SERIES[i], label=s)
        ax.set_xlabel("Coverage (accepted / all windows)", color=INK2, fontsize=8)
        ax.set_ylabel("Error rate among accepted", color=INK2, fontsize=8)
        ax.legend(frameon=False, fontsize=7)
        ax.set_title("Full system: coverage vs accepted error\n(threshold swept post hoc for illustration only)",
                     color=INK, fontsize=9, loc="left")
        save(fig, f"fig_coverage_{protocol}.png")

    # 8 ablation
    groups = {"clean": ["clean"], "one sensor missing": ["vib_missing", "cur_missing"],
              "flatline/dropout": [s for s in P["scenario"].unique() if s.startswith(("flatline_vib", "flatline_cur", "dropout_vib", "dropout_cur"))],
              "noise (all)": [s for s in P["scenario"].unique() if s.startswith("noise")],
              "clipping": [s for s in P["scenario"].unique() if s.startswith("clip")]}
    abl = [m for m in ["fusion_std", "fusion_masked", "std_qgate", "masked_qgate", "experts_qgate", "sys_no_abstain", "sys_full"] if m in models]
    if abl:
        fig, ax = plt.subplots(figsize=(10, 3.8))
        _style(ax)
        gnames = [g for g, sc in groups.items() if sc and P["scenario"].isin(sc).any()]
        w = 0.8 / len(abl)
        for i, m in enumerate(abl):
            vals = [P[(P["model"] == m) & P["scenario"].isin(groups[g])]["macro_f1"].mean() for g in gnames]
            ax.bar(np.arange(len(gnames)) + (i - (len(abl) - 1) / 2) * w, vals, width=w, color=SERIES[i % 8],
                   label=MODEL_LABEL[m], edgecolor=SURF, linewidth=1)
        ax.set_xticks(range(len(gnames)), gnames)
        ax.set_ylabel("Mean system macro-F1 over scenarios", color=INK2, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper right")
        ax.set_title("Ablation: masking vs quality gating vs routing vs abstention", color=INK, fontsize=10, loc="left")
        save(fig, f"fig_ablation_{protocol}.png")

    # 9 latency/memory
    if bench:
        ms = list(bench["models"])
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        _style(axes[0])
        _style(axes[1])
        lat = [bench["models"][m]["latency_batch1"]["median_ms"] for m in ms] + \
              [bench["bundle"]["end_to_end_both_sensors"]["median_ms"]]
        p95 = [bench["models"][m]["latency_batch1"]["p95_ms"] for m in ms] + \
              [bench["bundle"]["end_to_end_both_sensors"]["p95_ms"]]
        names = [MODEL_LABEL.get(m, m) for m in ms] + ["Bundle end-to-end"]
        x = np.arange(len(names))
        axes[0].bar(x, lat, color=SERIES[0], width=0.6, edgecolor=SURF, linewidth=2, label="median")
        axes[0].scatter(x, p95, color=SERIES[1], s=20, zorder=3, label="p95")
        axes[0].set_xticks(x, names, rotation=30, ha="right")
        axes[0].set_ylabel("ms (batch 1, CPU)", color=INK2, fontsize=8)
        axes[0].legend(frameon=False, fontsize=7)
        sz = [bench["models"][m]["state_dict_bytes"] / 1024 for m in ms] + [bench["bundle"]["files_bytes"] / 1024]
        axes[1].bar(x, sz, color=SERIES[2], width=0.6, edgecolor=SURF, linewidth=2)
        axes[1].set_xticks(x, names, rotation=30, ha="right")
        axes[1].set_ylabel("serialized size (KiB)", color=INK2, fontsize=8)
        save(fig, "fig_resources.png")
    return files


def _cost_cfg(run_dir: Path) -> dict:
    import yaml
    pol = yaml.safe_load((Path(run_dir) / "config_snapshot.yaml").read_text())["policy"]
    return {k: float(pol[k]) for k in ("cost_inspection", "cost_error", "cost_missed_fault_extra")}


def build_report(run_dir: Path, out_dir: Path) -> dict:
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mmeta = json.loads((run_dir / "data" / "manifest_meta.json").read_text())
    class_names = mmeta["class_names"]
    K = len(class_names)
    man = pd.read_csv(run_dir / "data" / "manifest.csv")
    bl = dict(man.groupby("bearing_id")["label"].first())
    counts = load_counts(run_dir)
    cost_cfg = _cost_cfg(run_dir)
    S = summarize(counts, K, bl, cost_cfg)
    S["cost_cfg"] = cost_cfg
    S["cost_units"] = cost_units(counts, K, cost_cfg)
    S["cost_units"].to_csv(out_dir / "decision_cost_per_fold_seed.csv", index=False)
    S["random_abstention"] = random_abstention_reference(counts, K, cost_cfg)
    S["random_abstention"].to_csv(out_dir / "abstention_vs_random_reference.csv", index=False)
    for k in ("pooled", "per_bearing", "per_condition"):
        S[k].to_csv(out_dir / f"metrics_{k}.csv", index=False)
    cov = coverage_curves(run_dir, ("clean", "vib_missing", "cur_missing", "noise_both_snr0"))
    cov.to_csv(out_dir / "coverage_curves.csv", index=False)
    bench_p = run_dir / "benchmark.json"
    bench = json.loads(bench_p.read_text()) if bench_p.exists() else None
    figs = []
    for prot in sorted(S["pooled"]["protocol"].unique()):
        cl = counts[(counts["scenario"] == "clean") & (counts["protocol"] == prot)]
        S["cms"] = {m: _cm(g, K) for m, g in cl.groupby("model")}
        figs += make_figures(S, cov if prot == "A" else None, bench if prot == "A" else None, class_names, out_dir, prot)
    q = []
    for f in sorted(run_dir.glob("protocol_*/fold_*/seed_*/quality_by_scenario.csv")):
        d = pd.read_csv(f)
        d["protocol"] = f.parts[-4].split("_")[1]
        q.append(d)
    if q:
        Q = pd.concat(q).groupby(["protocol", "scenario"], sort=False)[["vib_flagged", "cur_flagged"]].mean().reset_index()
        Q.to_csv(out_dir / "quality_detection.csv", index=False)
    snr = [pd.read_csv(f) for f in sorted(run_dir.glob("protocol_*/fold_*/seed_*/achieved_snr.csv")) if f.stat().st_size > 5]
    if snr:
        pd.concat(snr).groupby(["scenario", "modality", "target_snr_db"]).agg(
            achieved_mean=("achieved_mean", "mean"), achieved_min=("achieved_min", "min"),
            achieved_max=("achieved_max", "max"), n_undefined=("n_undefined", "sum")).reset_index().to_csv(
            out_dir / "achieved_snr.csv", index=False)
    from .paired import paired_table
    S["paired"] = paired_table(counts, K)
    S["paired"].to_csv(out_dir / "paired_comparisons.csv", index=False)
    S["quality"] = Q if q else None
    S["fold_table"] = fold_table(counts, K)
    S["fold_table"].to_csv(out_dir / "metrics_per_fold.csv", index=False)
    _write_results_md(S, class_names, out_dir, run_dir, figs, bench)
    return {"figures": figs, "out_dir": str(out_dir)}


def cost_units(counts: pd.DataFrame, K: int, cost_cfg: dict, models=("sys_no_abstain", "sys_full"),
               scenarios=("clean", "vib_missing", "cur_missing")) -> pd.DataFrame:
    """Decision cost, coverage and macro-F1 per (protocol, model, scenario, fold, seed) unit."""
    rows = []
    c = counts[counts["model"].isin(models) & counts["scenario"].isin(scenarios)]
    for (p, m, sc, f, sd), g in c.groupby(["protocol", "model", "scenario", "fold", "seed"]):
        cm = _cm(g, K)
        mm = metrics_from_confusion(cm)
        rows.append({"protocol": p, "model": m, "scenario": sc, "fold": f, "seed": sd,
                     "decision_cost": decision_cost_from_confusion(cm, cost_cfg), "coverage": mm["coverage"],
                     "macro_f1": mm["macro_f1"]})
    return pd.DataFrame(rows)


def random_abstention_reference(counts: pd.DataFrame, K: int, cost_cfg: dict) -> pd.DataFrame:
    """Arithmetic reference, not an experiment: expected decision cost if the full system abstained on
    the SAME fraction of windows but independently of correctness, i.e. per seed
    coverage_full * cost_no_abstain + (1 - coverage_full) * cost_inspection, then averaged over seeds.
    Uses the saved counts of sys_full and sys_no_abstain (same routes; only the threshold differs)."""
    rows = []
    c = counts[counts["model"].isin(["sys_full", "sys_no_abstain"])]
    for (p, sc), g in c.groupby(["protocol", "scenario"]):
        obs, ref = [], []
        for _, gs in g.groupby("seed"):
            a, b = _cm(gs[gs["model"] == "sys_full"], K), _cm(gs[gs["model"] == "sys_no_abstain"], K)
            if not a.sum() or not b.sum():
                continue
            cov = 1 - a[:, K].sum() / a.sum()
            obs.append(decision_cost_from_confusion(a, cost_cfg))
            ref.append(cov * decision_cost_from_confusion(b, cost_cfg) + (1 - cov) * cost_cfg["cost_inspection"])
        if obs:
            rows.append({"protocol": p, "scenario": sc, "full_system_cost": float(np.mean(obs)),
                         "random_abstention_expected_cost": float(np.mean(ref))})
    return pd.DataFrame(rows)


def fold_table(counts: pd.DataFrame, K: int) -> pd.DataFrame:
    rows = []
    c = counts[counts["scenario"].isin(["clean", "vib_missing", "cur_missing"])]
    for (p, m, sc, f), g in c.groupby(["protocol", "model", "scenario", "fold"]):
        vals = [metrics_from_confusion(_cm(x, K))["macro_f1"] for _, x in g.groupby("seed")]
        rows.append({"protocol": p, "model": m, "scenario": sc, "fold": f, "macro_f1_mean_over_seeds": float(np.mean(vals)),
                     "macro_f1_min": float(np.min(vals)), "macro_f1_max": float(np.max(vals)), "n_seeds": len(vals)})
    return pd.DataFrame(rows)


def _fmt(v, nd=3):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def _abstention_section(d: pd.DataFrame, units, prot: str, rnd=None, cc=None) -> list:
    """Routing without abstention vs the full system on every reported axis, incl. decision cost."""
    L = ["### Abstention trade-off: routing without abstention vs full system (decision cost: lower is better)", "",
         "| scenario | system | system macro-F1 | accepted macro-F1 | coverage | inspection rate | healthy false alarm | faults accepted as healthy | decision cost |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in ("clean", "vib_missing", "cur_missing"):
        for m in ("sys_no_abstain", "sys_full"):
            r = d[(d["model"] == m) & (d["scenario"] == s)]
            if not len(r):
                continue
            r = r.iloc[0]
            L.append(f"| {s} | {MODEL_LABEL[m]} | {_fmt(r.macro_f1)} | {_fmt(r.accepted_macro_f1)} | {_fmt(r.coverage)} | "
                     f"{_fmt(r.inspection_rate)} | {_fmt(r.healthy_false_alarm_rate)} | {_fmt(r.fault_missed_rate)} | "
                     f"{_fmt(r.decision_cost, 4)} |")
    if units is not None and len(units):
        u = units[units["protocol"] == prot]
        piv = u.pivot_table(index=["scenario", "fold", "seed"], columns="model", values="decision_cost")
        if {"sys_full", "sys_no_abstain"} <= set(piv.columns):
            L += ["", "Per (fold, seed) unit: decision cost of the full system minus routing without abstention "
                  "(negative = abstention lowered the cost). Folds are the independent units; seeds share test bearings.", "",
                  "| scenario | units lower / equal / higher cost (of n) | mean difference | per-fold mean difference (seeds averaged) |",
                  "|---|---|---|---|"]
            for s in ("clean", "vib_missing", "cur_missing"):
                if s not in set(piv.index.get_level_values(0)):
                    continue
                dd = piv.loc[s]["sys_full"] - piv.loc[s]["sys_no_abstain"]
                pf = dd.groupby(level=0).mean()
                L.append(f"| {s} | {int((dd < -1e-12).sum())} / {int((dd.abs() <= 1e-12).sum())} / {int((dd > 1e-12).sum())} (of {len(dd)}) | {dd.mean():+.4f} | "
                         + ", ".join(f"f{f}: {v:+.3f}" for f, v in pf.items()) + " |")
    if rnd is not None and len(rnd):
        r = rnd[(rnd["protocol"] == prot) & rnd["scenario"].isin(["clean", "vib_missing", "cur_missing"])]
        if len(r):
            ci = cc["cost_inspection"] if cc else float("nan")
            L += ["", "Reference (arithmetic on the saved counts, not an experiment): expected cost if the same fraction of "
                  "windows were sent to inspection independently of correctness, = coverage x cost(no abstention) + "
                  f"(1 - coverage) x {ci:g}. A full-system cost close to this reference means the cost gain comes from "
                  f"replacing average-cost windows by {ci:g}-cost inspections, not from the confidence ranking errors. "
                  f"For comparison, inspecting every window costs {ci:g}.", "",
                  "| scenario | full system cost | random-abstention reference |", "|---|---|---|"]
            for x in r.itertuples():
                L.append(f"| {x.scenario} | {x.full_system_cost:.4f} | {x.random_abstention_expected_cost:.4f} |")
    L.append("")
    return L


def _write_results_md(S, class_names, out_dir: Path, run_dir: Path, figs, bench):
    P = S["pooled"]
    snap = (run_dir / "config_snapshot.yaml").read_text()
    kind = "SYNTHETIC FIXTURE (not diagnostic evidence)" if "kind: synthetic" in snap else "Paderborn real data"
    cc = S.get("cost_cfg")
    L = [f"# Generated results: `{run_dir.name}`", "", f"**Data: {kind}.** Generated from saved evaluation outputs "
         f"in `{run_dir.as_posix()}`. Inspection requests are never counted as correct diagnoses.", "",
         "Metric definitions (see `src/motor_fault/evaluation/metrics.py`): macro-F1 and accepted macro-F1 average "
         f"over all {len(class_names)} task classes (a class with no correct accepted prediction contributes 0; "
         "accepted macro-F1 is undefined, `n/a`, when nothing is accepted). Between-fold SD: sample SD across outer "
         "folds after averaging the seeds of each fold. Fold-seed unit SD: SD over all (fold, seed) units, which "
         "treats seeds that share test bearings as if independent (shown for comparison only). Seed SD: SD across "
         "seeds of the pooled metric (same test bearings, so it reflects training randomness only).", ""]
    if cc:
        L += [f"Decision cost = mean per-window cost with the frozen policy weights: inspection {cc['cost_inspection']:g}, "
              f"wrong accepted prediction {cc['cost_error']:g}, plus {cc['cost_missed_fault_extra']:g} when a true fault "
              "is accepted as healthy; a correct accepted prediction costs 0. Lower is better. These weights are "
              "ASSUMED (set a priori in the config and used to calibrate the policy on validation data); they are not "
              "empirically established industrial costs.", ""]
    for prot in sorted(P["protocol"].unique()):
        d = P[(P["protocol"] == prot)]
        L += [f"## Protocol {prot}", "", "### Clean held-out bearings", "",
              "| model | macro-F1 (pooled) | between-fold SD | fold-seed unit SD | seed SD | bearing-balanced recall [95% cluster-bootstrap] | aggregate fault recall | healthy false-alarm | coverage | accepted macro-F1 | decision cost | correct / wrong / inspect |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in MODEL_ORDER:
            r = d[(d["model"] == m) & (d["scenario"] == "clean")]
            if not len(r):
                continue
            r = r.iloc[0]
            seed_sd = "0 (deterministic RF)" if m.startswith("rf_") else _fmt(r.macro_f1_seed_sd)
            L.append(f"| {MODEL_LABEL[m]} | {_fmt(r.macro_f1)} | {_fmt(r.between_fold_macro_f1_sd)} | "
                     f"{_fmt(r.fold_seed_unit_macro_f1_sd)} | {seed_sd} | "
                     f"{_fmt(r.bearing_balanced_recall)} [{_fmt(r.bbr_ci_lo)}, {_fmt(r.bbr_ci_hi)}] | {_fmt(r.fault_recall)} | "
                     f"{_fmt(r.healthy_false_alarm_rate)} | {_fmt(r.coverage)} | {_fmt(r.accepted_macro_f1)} | "
                     f"{_fmt(getattr(r, 'decision_cost', np.nan), 4)} | "
                     f"{r.n_correct:.0f} / {r.n_wrong:.0f} / {r.n_inspect:.0f} |")
        L += ["", "Per-class recall (clean):", "", "| model | " + " | ".join(class_names) + " |",
              "|---|" + "---|" * len(class_names)]
        for m in MODEL_ORDER:
            r = d[(d["model"] == m) & (d["scenario"] == "clean")]
            if len(r):
                L.append(f"| {MODEL_LABEL[m]} | " + " | ".join(_fmt(r.iloc[0][f'recall_{c}']) for c in range(len(class_names))) + " |")
        L += ["", "### Scenario table (system macro-F1; coverage in parentheses for the full system)", ""]
        scen = list(dict.fromkeys(d["scenario"]))
        cols = [m for m in ["rf_both", "cnn_vib", "cnn_cur", "fusion_std", "fusion_masked", "masked_qgate", "experts_qgate", "sys_no_abstain", "sys_full"] if m in set(d["model"])]
        L += ["| scenario | " + " | ".join(MODEL_LABEL[m] for m in cols) + " |", "|---|" + "---|" * len(cols)]
        for s in scen:
            cells = []
            for m in cols:
                r = d[(d["model"] == m) & (d["scenario"] == s)]
                if not len(r):
                    cells.append("")
                    continue
                r = r.iloc[0]
                cells.append(_fmt(r.macro_f1) + (f" ({_fmt(r.coverage, 2)})" if m == "sys_full" else ""))
            L.append(f"| {s} | " + " | ".join(cells) + " |")
        L += ["", "### Full system outcome breakdown by scenario", "",
              "| scenario | correct | wrong | inspect | fault recall | faults inspected | faults accepted as healthy | healthy false alarm | healthy inspected | accepted macro-F1 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for s in scen:
            r = d[(d["model"] == "sys_full") & (d["scenario"] == s)]
            if len(r):
                r = r.iloc[0]
                L.append(f"| {s} | {r.n_correct:.0f} | {r.n_wrong:.0f} | {r.n_inspect:.0f} | {_fmt(r.fault_recall)} | "
                         f"{_fmt(r.fault_inspected_rate)} | {_fmt(r.fault_missed_rate)} | {_fmt(r.healthy_false_alarm_rate)} | "
                         f"{_fmt(r.healthy_inspected_rate)} | {_fmt(r.accepted_macro_f1)} |")
        L.append("")
        if "decision_cost" in d.columns:
            L += _abstention_section(d, S.get("cost_units"), prot, S.get("random_abstention"), S.get("cost_cfg"))
    core = [m for m in ["rf_both", "cnn_vib", "cnn_cur", "fusion_std", "fusion_masked", "sys_no_abstain", "sys_full"] if m in set(P["model"])]
    FT = S.get("fold_table")
    if FT is not None and len(FT):
        for prot in sorted(FT["protocol"].unique()):
            ft = FT[(FT["protocol"] == prot) & (FT["scenario"] == "clean")]
            folds = sorted(ft["fold"].unique())
            L += [f"## Per-fold clean macro-F1, protocol {prot} (mean over seeds [min, max])", "",
                  "| model | " + " | ".join(f"fold {f}" for f in folds) + " |", "|---|" + "---|" * len(folds)]
            for m in core:
                cells = []
                for f in folds:
                    r = ft[(ft["model"] == m) & (ft["fold"] == f)]
                    cells.append(f"{r.iloc[0].macro_f1_mean_over_seeds:.2f} [{r.iloc[0].macro_f1_min:.2f}, {r.iloc[0].macro_f1_max:.2f}]" if len(r) else "")
                L.append(f"| {MODEL_LABEL[m]} | " + " | ".join(cells) + " |")
            L.append("")
    B = S["per_bearing"]
    if len(B):
        for prot in sorted(B["protocol"].unique()):
            b = B[(B["protocol"] == prot) & (B["scenario"] == "clean")]
            piv = b.pivot_table(index=["label", "bearing_id"], columns="model", values="accuracy").reindex(columns=core)
            L += [f"## Per held-out bearing, clean, protocol {prot} (correct-diagnosis rate, mean over seeds)", "",
                  "| bearing | class | " + " | ".join(MODEL_LABEL[m] for m in core) + " |", "|---|---|" + "---|" * len(core)]
            for (lab, bid), row in piv.iterrows():
                L.append(f"| {bid} | {class_names[int(lab)]} | " + " | ".join(_fmt(v, 2) for v in row.values) + " |")
            L.append("")
    C = S["per_condition"]
    if len(C):
        L += ["## Healthy false-alarm rate by operating condition (clean; denominator = all healthy windows of that condition)", ""]
        for prot in sorted(C["protocol"].unique()):
            c = C[(C["protocol"] == prot) & (C["scenario"] == "clean")]
            piv = c.pivot_table(index="condition_id", columns="model", values="healthy_false_alarm_rate").reindex(columns=core)
            mf = c.pivot_table(index="condition_id", columns="model", values="macro_f1").reindex(columns=core)
            L += [f"Protocol {prot}: false-alarm rate (macro-F1 in parentheses)", "",
                  "| condition | " + " | ".join(MODEL_LABEL[m] for m in core) + " |", "|---|" + "---|" * len(core)]
            for cond in piv.index:
                L.append(f"| {cond} | " + " | ".join(f"{_fmt(piv.loc[cond, m], 3)} ({_fmt(mf.loc[cond, m], 2)})" for m in core) + " |")
            L.append("")
        if {"A", "B"} <= set(C["protocol"]):
            ho = sorted(C[C["protocol"] == "B"]["condition_id"].unique())
            L += ["## Condition shift: same held-out bearings and condition, with vs. without that condition in training", "",
                  f"Held-out condition: {', '.join(ho)}. Protocol A trains on all four conditions (other bearings); "
                  "protocol B never sees the held-out condition in training or validation.", "",
                  "| model | scenario | A (condition seen) macro-F1 | B (condition held out) macro-F1 |", "|---|---|---|---|"]
            for sc in ("clean", "vib_missing", "cur_missing"):
                for m in core:
                    a = C[(C["protocol"] == "A") & (C["scenario"] == sc) & (C["model"] == m) & C["condition_id"].isin(ho)]
                    b_ = C[(C["protocol"] == "B") & (C["scenario"] == sc) & (C["model"] == m)]
                    if len(a) and len(b_):
                        L.append(f"| {MODEL_LABEL[m]} | {sc} | {_fmt(a.iloc[0].macro_f1)} | {_fmt(b_.iloc[0].macro_f1)} |")
            L.append("")
    PT = S.get("paired")
    if PT is not None and len(PT):
        L += ["## Paired comparisons (unit = held-out bearing; identical test windows)", "",
              "d = per-bearing correct-diagnosis rate of A minus B (mean over seeds). Wilcoxon p is exploratory and "
              "uncorrected for the many comparisons. Fold-seed units: pooled macro-F1 difference per (fold, seed).", "",
              "| protocol | comparison (A vs B) | scenario | mean d | median d | bearings A better / B better (of n) | Wilcoxon p | mean macro-F1 diff over fold-seed units | units A better |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in PT.itertuples():
            L.append(f"| {r.protocol} | {r.comparison} | {r.scenario} | {r.mean_bearing_acc_diff:+.3f} | {r.median_bearing_acc_diff:+.3f} | "
                     f"{r.bearings_a_better} / {r.bearings_b_better} (of {r.n_bearings}) | {_fmt(r.wilcoxon_p_exploratory, 3)} | "
                     f"{r.mean_unit_macro_f1_diff:+.3f} | {r.units_a_better}/{r.n_fold_seed_units} |")
        L.append("")
    if S.get("quality") is not None:
        L += ["## Quality-layer flag rates on TEST windows (fraction of windows whose modality was flagged unusable)", "",
              "| protocol | scenario | vibration flagged | current flagged |", "|---|---|---|---|"]
        for r in S["quality"].itertuples():
            L.append(f"| {r.protocol} | {r.scenario} | {r.vib_flagged:.3f} | {r.cur_flagged:.3f} |")
        L.append("")
    sp = out_dir / "achieved_snr.csv"
    if sp.exists():
        a = pd.read_csv(sp)
        L += ["## Achieved SNR check (SNR = 10 log10(var(x) / mean(n^2)) per channel and window)", "",
              "| scenario | modality | target dB | achieved min | achieved max | undefined (zero power) |", "|---|---|---|---|---|---|"]
        for r in a.itertuples():
            L.append(f"| {r.scenario} | {r.modality} | {r.target_snr_db:g} | {r.achieved_min:.6f} | {r.achieved_max:.6f} | {r.n_undefined} |")
        L.append("")
    if bench:
        L += ["## Resources (CPU)", "", "```json", json.dumps({"environment": bench["environment"],
              "models": {m: {"params": v["trainable_params"], "state_dict_bytes": v["state_dict_bytes"],
                             "median_ms": round(v["latency_batch1"]["median_ms"], 3), "p95_ms": round(v["latency_batch1"]["p95_ms"], 3)}
                         for m, v in bench["models"].items()},
              "bundle": {k: v for k, v in bench["bundle"].items()}}, indent=2, default=str), "```", ""]
    L += ["## Figures", ""] + [f"![{f}]({f})" for f in figs]
    (out_dir / "results.md").write_text("\n".join(L), encoding="utf-8")
