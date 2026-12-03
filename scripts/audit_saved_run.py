"""Independent, read-only audit of saved study artifacts; writes separate JSON evidence.

usage: python scripts/audit_saved_run.py [--out DIR]
The first audit's evidence is kept in artifacts/independent_audit/ (with a copy of the script that
produced it, audit_saved_run.original.py). By default this version writes to
artifacts/independent_audit_rerun/ so the original evidence is never overwritten.
Probes reflect the documented inference contract (src/motor_fault/inference/bundle.py) and the
fixed task-class metric definitions (src/motor_fault/evaluation/metrics.py); each probe records
whether the observed behaviour matches the contract ("contract_ok").
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch

from motor_fault.config import fingerprint, load_config
from motor_fault.data.manifest import manifest_fingerprint
from motor_fault.data.splits import build_splits, window_subsets
from motor_fault.inference.bundle import Bundle, InputContractError, ShortRecordingError
from motor_fault.preprocessing.cache import cache_key, WindowStore
from motor_fault.evaluation.metrics import metrics
from motor_fault.training.neural import load_checkpoint, predict_logits, state_avail
from motor_fault.preprocessing.normalize import ChannelStandardizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/independent_audit_rerun")
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = load_config("configs/full.yaml")
    root = Path("artifacts/runs/full")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(root / "data/manifest.csv")
    splits = json.loads((root / "splits.json").read_text())
    store = WindowStore(Path(cfg["preprocessing"]["cache_root"]) / cache_key(man[man.included].reset_index(drop=True), cfg["preprocessing"]),
                        cfg["preprocessing"]["window_s"], cfg["preprocessing"]["overlap"])
    checks = []

    def check(name, ok):
        checks.append({"check": name, "passed": bool(ok)})

    manifest_meta = json.loads((root / "data/manifest_meta.json").read_text())
    check("manifest fingerprint", manifest_fingerprint(man, manifest_meta.get("fingerprint_version", 1)) == manifest_meta["fingerprint"])
    check("regenerated splits", splits == build_splits(man, cfg, ["healthy", "outer_ring", "inner_ring"]))
    check("each included bearing tested once", Counter(b for f in splits["folds"] for b in f["test"]) == Counter(man[man.included].bearing_id.unique()))
    totals = []
    checkpoints = 0
    for prot in ("A", "B"):
        for fold in splits["folds"]:
            fd = root / f"protocol_{prot}" / f"fold_{fold['fold']}"
            sub = window_subsets(store.windows, fold, prot, splits["heldout_condition"],
                                 cfg["preprocessing"]["max_train_windows_per_recording"], cfg["seed"] + fold["fold"])
            expected = store.windows.iloc[sub["test"]].groupby(["bearing_id", "condition_id", "label"]).size().sort_index()
            check(f"{prot}/{fold['fold']} train normalization count", json.loads((fd / "standardizer.json").read_text())["n_fit"] == len(sub["train"]))
            for seed in cfg["neural"]["seeds"]:
                sd = fd / f"seed_{seed}"
                done = json.loads((sd / "done.json").read_text())
                counts = pd.read_csv(sd / "counts.csv.gz")
                check(f"{prot}/{fold['fold']}/{seed} scenarios", counts.scenario.nunique() == done["n_scenarios"] == (29 if prot == "A" else 3))
                for (model, scenario), g in counts.groupby(["model", "scenario"]):
                    actual = g.groupby(["bearing_id", "condition_id", "true"])["count"].sum().sort_index()
                    check(f"{prot}/{fold['fold']}/{seed}/{model}/{scenario} test support", actual.index.tolist() == expected.index.tolist() and np.array_equal(actual.values, expected.values))
                for model in ("cnn_vib", "cnn_cur", "fusion_std", "fusion_masked"):
                    blob = torch.load(sd / f"{model}.pt", map_location="cpu", weights_only=True)
                    meta = blob["meta"]
                    check(f"{prot}/{fold['fold']}/{seed}/{model} metadata", meta["config_fingerprint"] == fingerprint(cfg) and meta["split_fingerprint"] == splits["fingerprint"] and meta["protocol"] == prot and meta["fold"] == fold["fold"] and meta["seed"] == seed)
                    checkpoints += 1
                totals.append(counts)
    counts = pd.concat(totals, ignore_index=True)
    for prot in ("A", "B"):
        fold = splits["folds"][0]
        sub = window_subsets(store.windows, fold, prot, splits["heldout_condition"],
                             cfg["preprocessing"]["max_train_windows_per_recording"], cfg["seed"])
        v, c = store.get(sub["test"])
        fd = root / f"protocol_{prot}" / "fold_0"
        std = ChannelStandardizer.from_state(json.loads((fd / "standardizer.json").read_text()))
        z = std.transform(np.concatenate([v, c], axis=1))
        model, _ = load_checkpoint(fd / "seed_0/fusion_masked.pt")
        for scenario, state in (("clean", "both"), ("cur_missing", "vib_only")):
            pred = predict_logits(model, z[:, :1], z[:, 1:], state_avail(len(z), state)).argmax(1)
            actual = store.windows.iloc[sub["test"]][["bearing_id", "condition_id", "label"]].copy().rename(columns={"label": "true"})
            actual["pred"] = pred
            actual = actual.groupby(["bearing_id", "condition_id", "true", "pred"]).size().sort_index()
            reference = counts[(counts.protocol == prot) & (counts.fold == 0) & (counts.seed == 0) & (counts.model == "fusion_masked") & (counts.scenario == scenario)]
            reference = reference.groupby(["bearing_id", "condition_id", "true", "pred"])["count"].sum().sort_index()
            check(f"{prot}/0/0/fusion_masked/{scenario} replayed checkpoint predictions", actual.equals(reference))
        print(f"Replayed protocol {prot} fold 0 seed 0 masked-fusion clean and missing-current predictions", flush=True)
        del v, c, z, model
    saved = pd.read_csv("reports/full/metrics_pooled.csv")
    corrected_p = Path("reports/full_corrected/metrics_pooled.csv")
    corrected = pd.read_csv(corrected_p) if corrected_p.exists() else None
    policy_costs = []
    for (prot, model, scenario, seed), g in counts[counts.model.isin(["sys_full", "sys_no_abstain"])].groupby(["protocol", "model", "scenario", "seed"]):
        pred, y, n = g.pred.to_numpy(), g.true.to_numpy(), g["count"].to_numpy()
        pc = cfg["policy"]
        cost = ((pred == -1) * pc["cost_inspection"] + ((pred >= 0) & (pred != y)) * pc["cost_error"]
                + ((pred == 0) & (y != 0)) * pc["cost_missed_fault_extra"])
        policy_costs.append({"protocol": prot, "model": model, "scenario": scenario, "seed": int(seed), "mean_cost": float(np.sum(cost * n) / n.sum())})
    if corrected is not None:  # corrected report's decision cost = mean over seeds of these independent values
        pcm = pd.DataFrame(policy_costs).groupby(["protocol", "model", "scenario"])["mean_cost"].mean()
        for (prot, model, scenario), v in pcm.items():
            r = corrected[(corrected.protocol == prot) & (corrected.model == model) & (corrected.scenario == scenario)]
            check(f"{prot}/{model}/{scenario} corrected-report decision cost", len(r) == 1 and np.isclose(r.iloc[0].decision_cost, v, atol=1e-12))
    scores = []
    for (prot, model, scenario), g in counts.groupby(["protocol", "model", "scenario"]):
        vals = []
        for _, gs in g.groupby("seed"):
            # Independent sklearn computation from the saved compressed confusion rows.
            y = np.repeat(gs.true.to_numpy(), gs["count"].to_numpy())
            pred = np.repeat(gs.pred.to_numpy(), gs["count"].to_numpy())
            vals.append(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0))
        score = float(np.mean(vals))
        r = saved[(saved.protocol == prot) & (saved.model == model) & (saved.scenario == scenario)]
        check(f"{prot}/{model}/{scenario} saved macro-F1", len(r) == 1 and np.isclose(r.iloc[0].macro_f1, score, atol=1e-12))
        if corrected is not None:
            r = corrected[(corrected.protocol == prot) & (corrected.model == model) & (corrected.scenario == scenario)]
            check(f"{prot}/{model}/{scenario} corrected-report macro-F1", len(r) == 1 and np.isclose(r.iloc[0].macro_f1, score, atol=1e-12))
        if scenario in ("clean", "vib_missing", "cur_missing"):
            scores.append({"protocol": prot, "model": model, "scenario": scenario, "macro_f1": score})

    bundle = Bundle(root)
    probes = {}

    def probe(name, fn, expect):
        """expect(result_or_exception) -> bool: does the behaviour match the documented contract?"""
        try:
            r = fn()
            probes[name] = {"result": r}
            ok = expect(r, None)
        except Exception as e:
            probes[name] = {"exception": type(e).__name__, "message": str(e)}
            ok = expect(None, e)
        probes[name]["contract_ok"] = bool(ok)
        check(f"probe {name}", ok)

    def flags(r, mod):
        return [w["sensor_quality_flags"][mod] for w in r]

    v, c = store.get(np.array([0]))
    probe("both_inputs_none", lambda: bundle.predict_windows(None, None),
          lambda r, e: e is None and len(r) == 1 and r[0]["status"] == "inspection_required" and r[0]["reason"] == "no_usable_sensor")
    probe("both_inputs_none_n_requests_3", lambda: len(bundle.predict_windows(None, None, n_requests=3)), lambda r, e: r == 3)
    probe("short_vibration", lambda: bundle.predict_windows(v[:, :, :-1], c),
          lambda r, e: e is None and flags(r, "vibration") == [["bad_length"]] and r[0]["usable_state"] in ("cur_only", "none"))
    probe("empty_vibration", lambda: bundle.predict_windows(v[:, :, :0], c),
          lambda r, e: e is None and flags(r, "vibration") == [["unavailable"]] and r[0]["usable_state"] in ("cur_only", "none"))
    probe("batch_mismatch", lambda: bundle.predict_windows(np.concatenate([v, v]), c),
          lambda r, e: isinstance(e, InputContractError))
    probe("short_raw_recording", lambda: bundle.windows_from_raw(np.ones((1, 100)), np.ones((2, 100)), 64000),
          lambda r, e: isinstance(e, ShortRecordingError))
    probe("short_raw_recording_predict_recording", lambda: bundle.predict_recording(np.ones((1, 100)), np.ones((2, 100)), 64000)["summary"],
          lambda r, e: e is None and r["reason"] == "recording_too_short" and r["recording_status"] == "inspection_required")
    probe("unsupported_raw_rate", lambda: tuple(a.shape for a in bundle.windows_from_raw(np.ones((1, 20000)), np.ones((2, 20000)), 44100)),
          lambda r, e: isinstance(e, InputContractError))
    probe("both_marked_unavailable", lambda: bundle.predict_windows(v, c, False, False),
          lambda r, e: e is None and r[0]["reason"] == "no_usable_sensor")
    # Recreate the benchmark's random inputs exactly (benchmark.py), then record the actual executed route.
    rng = np.random.default_rng(0)
    rng.standard_normal((1, 1, bundle.win))
    rng.standard_normal((1, 2, bundle.win))
    n64 = bundle.min_raw_samples(64000.0)
    vr = rng.standard_normal((1, n64))
    cr = rng.standard_normal((2, n64))
    wv, wc = bundle.windows_from_raw(vr, cr, 64000)
    probe("benchmark_both_actual_route", lambda: bundle.predict_windows(wv[:1], wc[:1]), lambda r, e: e is None and len(r) == 1)
    probe("benchmark_vibration_only_actual_route", lambda: bundle.predict_windows(wv[:1], None),
          lambda r, e: e is None and r[0]["usable_state"] in ("vib_only", "none"))
    # Predicting an absent class must penalize the fixed task-class macro metric.
    y, pred = np.array([0, 1]), np.array([0, 2])
    impl = metrics(y, pred, 3)["accepted_macro_f1"]
    ref = f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)
    probes["accepted_macro_f1_class_support"] = {"implementation": impl, "sklearn_fixed_labels": ref,
                                                  "contract_ok": bool(np.isclose(impl, ref))}
    check("probe accepted_macro_f1_class_support", np.isclose(impl, ref))
    result = {"units": len(totals), "checkpoints": checkpoints, "windows": len(store.windows),
              "checks_run": len(checks), "failed_checks": [c for c in checks if not c["passed"]],
              "headline_scores": scores, "probes": probes}
    result["clean_policy_costs"] = pd.DataFrame(policy_costs).query("scenario == 'clean'").groupby(["protocol", "model"])["mean_cost"].mean().reset_index().to_dict("records")
    pd.DataFrame(policy_costs).to_csv(out / "policy_costs.csv", index=False)
    (out / "evidence.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "headline_scores"}, indent=2))


if __name__ == "__main__":
    main()
