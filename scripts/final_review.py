"""Read-only review of complete study/ablation artifacts; evidence goes to artifacts/final_review."""
import gc
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import f1_score

from motor_fault.config import load_config, fingerprint
from motor_fault.data.manifest import manifest_fingerprint
from motor_fault.data.paderborn import read_recording
from motor_fault.data.splits import window_subsets
from motor_fault.inference.bundle import Bundle
from motor_fault.preprocessing.cache import cache_key, WindowStore
from motor_fault.preprocessing.signal import decimate, EDGE_TRIM_S
from motor_fault.training.neural import load_checkpoint


OUT = Path("artifacts/final_review")
MODELS = ["cnn_vib", "cnn_cur", "fusion_std", "fusion_masked"]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT))
    OUT = Path(parser.parse_args().out)
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    evidence = {"checks": [], "probes": {}, "scope": "No training; original artifacts unchanged."}

    def check(name, ok, detail=None):
        evidence["checks"].append({"name": name, "passed": bool(ok), "detail": detail})

    orig = Path("artifacts/runs/full")
    abl = Path("artifacts/runs/ablation_matched_selection")
    freeze = Path("artifacts/ablation_matched_selection_freeze")
    changes, missing = [], []
    lines = (freeze / "originals_before.sha256").read_text().splitlines()
    for line in lines:
        expected, file = line.split(" *", 1)
        p = Path(file)
        if not p.exists():
            missing.append(file)
        elif sha(p) != expected:
            changes.append(file)
    check("570 historical file hash inventory", len(lines) == 570 and not missing and changes == ["reports/full_corrected/research_report.md"], {"files": len(lines), "changed": changes, "missing": missing})
    check("frozen ablation config", sha("configs/ablation_matched_selection.yaml") == sha(freeze / "ablation_matched_selection.frozen.yaml"))
    reuse = json.loads((abl / "reused_from.json").read_text())
    reuse_bad = [f for f in reuse["files"] if sha(abl / f) != sha(orig / f)]
    check("70 reused files equal original sources", len(reuse["files"]) == 70 and not reuse_bad, reuse_bad)
    all_counts = {}
    checkpoint_count = 0
    rf_count = 0
    for root, units in ((orig, 36), (abl, 18)):
        cfg = yaml.safe_load((root / "config_snapshot.yaml").read_text())
        man = pd.read_csv(root / "data/manifest.csv")
        split = json.loads((root / "splits.json").read_text())
        p = cfg["preprocessing"]
        store = WindowStore(Path(p["cache_root"]) / cache_key(man[man.included].reset_index(drop=True), p), p["window_s"], p["overlap"])
        done = sorted(root.glob("protocol_*/fold_*/seed_*/done.json"))
        check(f"{root.name}: completed units", len(done) == units, len(done))
        frames = []
        for marker in done:
            sd = marker.parent
            fold = int(sd.parent.name.split("_")[1])
            seed = int(sd.name.split("_")[1])
            prot = sd.parent.parent.name.split("_")[1]
            sub = window_subsets(store.windows, split["folds"][fold], prot, split["heldout_condition"], p["max_train_windows_per_recording"], cfg["seed"] + fold)
            c = pd.read_csv(sd / "counts.csv.gz")
            expected = store.windows.iloc[sub["test"]].groupby(["bearing_id", "condition_id", "label"]).size()
            support_ok = True
            for _, g in c.groupby(["model", "scenario"]):
                actual = g.groupby(["bearing_id", "condition_id", "true"])["count"].sum()
                support_ok &= actual.index.tolist() == expected.index.tolist() and np.array_equal(actual.values, expected.values)
            check(f"{root.name}/{prot}/{fold}/{seed}: evaluation support", support_ok)
            check(f"{root.name}/{prot}/{fold}/{seed}: valid counts", c["count"].gt(0).all() and c["pred"].isin([-1, 0, 1, 2]).all() and c["true"].isin([0, 1, 2]).all() and c.model.nunique() == 12)
            with np.load(sd / "confidence.npz") as z:
                conf_ok = all(z[f"{s}__y"].shape == (len(sub["test"]),) for s in c.scenario.unique())
            check(f"{root.name}/{prot}/{fold}/{seed}: confidence arrays readable", conf_ok)
            policy = json.loads((sd / "policy.json").read_text())
            check(f"{root.name}/{prot}/{fold}/{seed}: policy finite", all(np.isfinite(v) and v > 0 for v in policy["temperatures"].values()))
            for model in MODELS:
                loaded, meta = load_checkpoint(sd / f"{model}.pt")
                check(f"{root.name}/{prot}/{fold}/{seed}/{model}: checkpoint metadata", meta["kind"] == model and meta["split_fingerprint"] == split["fingerprint"] and meta["fold"] == fold and meta["seed"] == seed and meta["protocol"] == prot)
                check(f"{root.name}/{prot}/{fold}/{seed}/{model}: standardizer matches", meta["standardizer"] == json.loads((sd.parent / "standardizer.json").read_text()))
                if root == abl and model == "fusion_std":
                    check(f"ablation/{fold}/{seed}: matched selection", meta["train_info"].get("selection_states") == ["both", "vib_only", "cur_only"] and meta["config_fingerprint"] == fingerprint(cfg))
                checkpoint_count += 1
                del loaded
            frames.append(c)
        for f in sorted(root.glob("protocol_*/fold_*/rf_models.pkl")):
            with open(f, "rb") as fh:
                rf = pickle.load(fh)
            check(f"{root.name}/{f.parent.parent.name}/{f.parent.name}: RF bundle", set(rf) == {"rf_vib", "rf_cur", "rf_both"} and all(len(m.clf.estimators_) == 300 for m in rf.values()))
            rf_count += 1
            del rf
            gc.collect()
        c = pd.concat(frames, ignore_index=True)
        all_counts[root.name] = c
        report = Path("reports/full_corrected" if root == orig else "reports/ablation_matched_selection")
        table = pd.read_csv(report / "metrics_pooled.csv")
        for key, g in c.groupby(["protocol", "model", "scenario"]):
            vals = []
            for _, gs in g.groupby("seed"):
                y = np.repeat(gs.true.to_numpy(), gs["count"].to_numpy())
                pred = np.repeat(gs.pred.to_numpy(), gs["count"].to_numpy())
                vals.append(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0))
            row = table[(table.protocol == key[0]) & (table.model == key[1]) & (table.scenario == key[2])]
            check(f"{root.name}/{key}: reported F1", len(row) == 1 and np.isclose(row.iloc[0].macro_f1, np.mean(vals), atol=1e-12))
        # Independently refit all channel moments from only the saved training subsets in bounded batches.
        for prot in cfg["protocols"]:
            for fold in split["folds"]:
                sub = window_subsets(store.windows, fold, prot, split["heldout_condition"], p["max_train_windows_per_recording"], cfg["seed"] + fold["fold"])
                sums, ss, n = np.zeros(3), np.zeros(3), 0
                for start in range(0, len(sub["train"]), 100):
                    v, cur = store.get(sub["train"][start:start + 100])
                    x = np.concatenate([v, cur], axis=1).astype(np.float64)
                    sums += x.sum(axis=(0, 2))
                    ss += (x * x).sum(axis=(0, 2))
                    n += x.shape[0] * x.shape[2]
                mean = sums / n
                sdv = np.sqrt(ss / n - mean ** 2)
                state = json.loads((root / f"protocol_{prot}/fold_{fold['fold']}/standardizer.json").read_text())
                check(f"{root.name}/{prot}/{fold['fold']}: train-only normalization independently refit", np.allclose(state["mean"], mean, atol=1e-10) and np.allclose(state["std"], sdv, atol=1e-10))
        print(f"Verified {root.name}: {len(done)} units", flush=True)

    # Compare deterministic preprocessing directly against real source recordings at six positions.
    for idx in np.linspace(0, len(store.recs) - 1, 6, dtype=int):
        row = store.recs.iloc[idx]
        rec = read_recording(row.source_path)
        raw = np.concatenate([rec.vibration, rec.current])
        x = decimate(raw, store.meta["decimation"])
        edge = int(round(EDGE_TRIM_S * store.fs))
        expected = x[:, edge:edge + store.meta["n_samples"]].astype(np.float32)
        check(f"source/cache exact recording {row.recording_id}", np.array_equal(expected, store.signals[idx]))
    bundle = Bundle(orig)
    def probe(name, fn):
        try:
            evidence["probes"][name] = {"result": fn()}
        except Exception as e:
            evidence["probes"][name] = {"exception": type(e).__name__, "message": str(e)}
    probe("fractional_request_count", lambda: len(bundle.predict_windows(None, None, n_requests=2.8)))
    probe("negative_fraction_request_count", lambda: len(bundle.predict_windows(None, None, n_requests=-0.5)))
    probe("shortest_raw_boundary", lambda: tuple(x.shape for x in bundle.windows_from_raw(np.ones((1, bundle.min_raw_samples(64000) - 1)), np.ones((2, bundle.min_raw_samples(64000) - 1)), 64000)))
    man = pd.read_csv(orig / "data/manifest.csv")
    altered = man.copy()
    altered["timing_ok"] = ~altered.timing_ok
    evidence["probes"]["manifest_timing_flags_invalidate_fingerprint"] = {"result": manifest_fingerprint(man) != manifest_fingerprint(altered)}
    evidence["totals"] = {"checkpoints_loaded": checkpoint_count, "RF_bundles_loaded": rf_count, "checks": len(evidence["checks"]), "failed": sum(not c["passed"] for c in evidence["checks"])}
    (OUT / "expanded_evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps({"totals": evidence["totals"], "failed": [c for c in evidence["checks"] if not c["passed"]], "probes": evidence["probes"]}, indent=2))


if __name__ == "__main__":
    main()
