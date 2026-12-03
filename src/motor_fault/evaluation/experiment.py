"""End-to-end experiment runner: per protocol x outer fold x seed.

For each (protocol, fold):
  1. bearing-disjoint train / val / test windows (asserted)       [splits.window_subsets]
  2. fit standardizer + quality checker on TRAIN windows only
  3. feature baselines (RF vib / cur / both), grid-searched on VAL
  4. CNNs: cnn_vib, cnn_cur, fusion_std, fusion_masked (+ optional noise-aug ablation), per seed,
     lr grid + early stopping on VAL
  5. policy routes / temperatures / thresholds / conflict switch calibrated on VAL, frozen
  6. TEST: every simulated-disturbance scenario applied to identical seeded test windows;
     raw models and policy variants evaluated; confusion counts saved per bearing x condition
Outputs are resumable: a (protocol, fold, seed) unit with a done.json is skipped.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import fingerprint, save_snapshot
from ..data.manifest import load_manifest
from ..data.splits import build_splits, window_subsets
from ..disturbances.engine import apply_scenario, build_scenarios
from ..features.baseline import FeatureModel, extract_all, fit_with_search
from ..policy.quality import QualityChecker
from ..policy.router import INSPECT, PolicyConfig, STATE_AVAIL, calibrate_policy, decide
from ..preprocessing.cache import WindowStore, build_cache
from ..preprocessing.normalize import ChannelStandardizer
from ..training.neural import predict_logits, save_checkpoint, train_model, load_checkpoint, state_avail
from .metrics import confusion

NEURAL = ["cnn_vib", "cnn_cur", "fusion_std", "fusion_masked"]
RAW_MODELS = ["rf_vib", "rf_cur", "rf_both"] + NEURAL
POLICY_VARIANTS = ["sys_full", "sys_no_abstain", "experts_qgate", "std_qgate", "masked_qgate"]


def run_dir(cfg) -> Path:
    return Path(cfg["output_root"]) / cfg["name"]


class Logger:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def prepare(cfg) -> tuple[WindowStore, pd.DataFrame, dict, dict]:
    rd = run_dir(cfg)
    man, mmeta = load_manifest(rd / "data")
    cache = build_cache(man, cfg["preprocessing"])
    p = cfg["preprocessing"]
    store = WindowStore(cache, p["window_s"], p["overlap"])
    splits_path = rd / "splits.json"
    class_names = mmeta["class_names"]
    splits = build_splits(man, cfg, class_names)
    if splits_path.exists():
        old = json.loads(splits_path.read_text())
        if old["fingerprint"] != splits["fingerprint"]:
            raise RuntimeError(f"{splits_path} differs from regenerated splits; refusing to mix runs")
    splits_path.write_text(json.dumps(splits, indent=2))
    return store, man, mmeta, splits


def _norm(std: ChannelStandardizer, vib, cur):
    x = std.transform(np.concatenate([vib, cur], axis=1))
    return x[:, :1], x[:, 1:]


def _features_with_availability(vib, cur, avail, fs, edges):
    """Features only where a modality is delivered; undelivered rows get zeros (overwritten by
    train-mean imputation in FeatureModel or ignored because the route abstains)."""
    from ..features.extract import BASE_FEATURES, modality_features

    F = {}
    for m, x, a in (("vib", vib, avail[:, 0] > 0), ("cur", cur, avail[:, 1] > 0)):
        nfeat = x.shape[1] * (len(BASE_FEATURES) + len(edges) - 1)
        out = np.zeros((len(x), nfeat))
        if a.any():
            out[a] = modality_features(x[a], fs, edges, m)[0]
        F[m] = out
    return F


ALL_STAGES = frozenset({"train", "calibrate", "evaluate"})


def run_fold(cfg, store: WindowStore, mmeta: dict, splits: dict, protocol: str, fold: dict, log: Logger,
             stages=ALL_STAGES):
    rd = run_dir(cfg) / f"protocol_{protocol}" / f"fold_{fold['fold']}"
    rd.mkdir(parents=True, exist_ok=True)
    K = len(mmeta["class_names"])
    ncfg = cfg["neural"]
    seeds = ncfg["seeds"]
    if all((rd / f"seed_{s}" / "done.json").exists() for s in seeds):
        log(f"protocol {protocol} fold {fold['fold']}: done, skipping")
        return
    pp = cfg["preprocessing"]
    sub = window_subsets(store.windows, fold, protocol, splits["heldout_condition"],
                         pp["max_train_windows_per_recording"], cfg["seed"] + fold["fold"])
    W = store.windows
    y = W["label"].to_numpy()
    (rd / "subset_sizes.json").write_text(json.dumps({k: int(len(v)) for k, v in sub.items()}))
    log(f"protocol {protocol} fold {fold['fold']}: train={len(sub['train'])} val={len(sub['val'])} "
        f"test={len(sub['test'])} windows; test bearings {fold['test']}")
    vtr, ctr = store.get(sub["train"])
    vva, cva = store.get(sub["val"])
    vte, cte = store.get(sub["test"])
    ytr, yva, yte = y[sub["train"]], y[sub["val"]], y[sub["test"]]

    std = ChannelStandardizer().fit(np.concatenate([vtr, ctr], axis=1))
    qc = QualityChecker(cfg["policy"]["quality"], store.win).fit(vtr, ctr)
    (rd / "standardizer.json").write_text(json.dumps(std.state()))
    (rd / "quality.json").write_text(json.dumps(qc.state()))
    u_val, fv_val, fc_val = qc.check_batch(vva, cva, np.ones((len(yva), 2)))
    qc_fp = {"val_vib_flag_rate": float(1 - u_val[:, 0].mean()), "val_cur_flag_rate": float(1 - u_val[:, 1].mean()),
             "val_vib_flags": pd.Series([f for fl in fv_val for f in fl]).value_counts().to_dict(),
             "val_cur_flags": pd.Series([f for fl in fc_val for f in fl]).value_counts().to_dict()}
    (rd / "quality_val_false_flags.json").write_text(json.dumps(qc_fp, indent=2))
    log(f"  quality false-flag rate on clean val: vib {qc_fp['val_vib_flag_rate']:.4f} cur {qc_fp['val_cur_flag_rate']:.4f}")

    edges = cfg["features"]["band_edges_hz"]
    fs = store.fs
    rf_path = rd / "rf_models.pkl"
    if rf_path.exists():
        rf = pickle.loads(rf_path.read_bytes())
    elif "train" not in stages:
        raise FileNotFoundError(f"{rf_path} missing; run `python -m motor_fault train --config ...` first")
    else:
        t0 = time.time()
        Ftr, Fva = extract_all(vtr, ctr, fs, edges), extract_all(vva, cva, fs, edges)
        rf, rf_log = {}, {}
        for m in ("vib", "cur", "both"):
            rf[f"rf_{m}"], rf_log[m] = fit_with_search(m, Ftr, ytr, Fva, yva, K, cfg["feature_model"], cfg["seed"])
        rf_path.write_bytes(pickle.dumps(rf))
        (rd / "rf_search.json").write_text(json.dumps(rf_log, indent=2))
        log(f"  RF baselines fitted in {time.time() - t0:.1f}s: " + ", ".join(
            f"{m}={max(r['val_macro_f1'] for r in rf_log[m]):.3f}" for m in rf_log))

    ntr_v, ntr_c = _norm(std, vtr, ctr)
    nva_v, nva_c = _norm(std, vva, cva)
    data = {"vib_tr": ntr_v, "cur_tr": ntr_c, "y_tr": ytr, "vib_va": nva_v, "cur_va": nva_c, "y_va": yva}
    scenarios = build_scenarios(cfg["disturbances"])
    if protocol == "B":
        keep = set(cfg["disturbances"]["protocol_b_scenarios"])
        scenarios = [s for s in scenarios if s.name in keep]
    only = cfg["disturbances"].get("only_scenarios")  # optional bounded runs (not set in the original study)
    if only:
        unknown = set(only) - {s.name for s in build_scenarios(cfg["disturbances"])}
        if unknown:
            raise ValueError(f"disturbances.only_scenarios: unknown scenarios {sorted(unknown)}")
        scenarios = [s for s in scenarios if s.name in set(only)]
    neural_kinds = NEURAL + (["fusion_masked_noiseaug"] if ncfg.get("noise_augmentation") else [])
    # ---- phase 1: train / calibrate per seed (resumable per checkpoint). A unit with done.json is
    # complete and skipped by every stage (delete the seed directory to recompute it).
    ctx = {}
    for seed in seeds:
        sd = rd / f"seed_{seed}"
        if (sd / "done.json").exists():
            continue
        sd.mkdir(exist_ok=True)
        models, infos = {}, {}
        for kind in neural_kinds:
            ck = sd / f"{kind}.pt"
            if ck.exists():
                models[kind], meta = load_checkpoint(ck)
                infos[kind] = meta["train_info"]
                continue
            if "train" not in stages:
                raise FileNotFoundError(f"{ck} missing; run `python -m motor_fault train --config ...` first")
            best = None
            for lr in ncfg["lr_grid"]:
                m, info = train_model(kind, data, K, ncfg, seed, lr, log=log)
                if best is None or info["best_val_score"] > best[1]["best_val_score"]:
                    best = (m, info)
            models[kind], infos[kind] = best
            meta = {"kind": kind, "n_classes": K, "ncfg": ncfg, "train_info": best[1],
                    "config_fingerprint": fingerprint(cfg), "split_fingerprint": splits["fingerprint"],
                    "protocol": protocol, "fold": fold["fold"], "seed": seed,
                    "standardizer": std.state(), "class_names": mmeta["class_names"]}
            save_checkpoint(ck, best[0], meta)
            log(f"  {kind}: best val {best[1]['best_val_score']:.4f} at epoch {best[1]['best_epoch']} "
                f"(lr {best[1]['lr']:g}, {best[1]['train_time_s']:.0f}s, {best[1]['n_params']} params)")
        (sd / "train_info.json").write_text(json.dumps(infos, indent=2, default=float))

        val_cache = {}

        def val_logits(m, s, _models=models, _cache=val_cache):
            if (m, s) not in _cache:
                _cache[(m, s)] = predict_logits(_models[m], nva_v, nva_c, state_avail(len(yva), s))
            return _cache[(m, s)]

        ppath = sd / "policy.json"
        if "calibrate" in stages:
            pc = calibrate_policy(val_logits, yva, K, cfg["policy"], list(models))
            ppath.write_text(pc.to_json())
            (sd / "variants.json").write_text(json.dumps(
                {k: json.loads(v[0].to_json()) | {"abstention": v[1]}
                 for k, v in _policy_variants(pc, val_logits, yva).items()}, indent=2, default=float))
            log(f"  seed {seed} policy: routes {pc.routes} thresholds {pc.thresholds} conflict={pc.conflict_enabled}")
        if "evaluate" not in stages:
            continue
        if not ppath.exists():
            raise FileNotFoundError(f"{ppath} missing; run `python -m motor_fault calibrate --config ...` first")
        pc = PolicyConfig.from_dict(json.loads(ppath.read_text()))
        ctx[seed] = {"dir": sd, "models": models, "variants": _policy_variants(pc, val_logits, yva),
                     "rows": [], "conf": [], "q": []}
    if not ctx:
        return

    # ---- phase 2: scenario-major evaluation. Disturbance realizations, quality flags, features and
    # RF predictions do not depend on the network seed, so they are computed once per scenario and
    # shared by all seeds (identical test inputs for every model by construction).
    meta_cols = W.iloc[sub["test"]][["bearing_id", "condition_id", "recording_id"]].reset_index(drop=True)
    snr_rows = []

    def add_rows(store_rows, m, pr, sc):
        df = meta_cols.copy()
        df["true"], df["pred"] = yte, pr
        g = df.groupby(["bearing_id", "condition_id", "true", "pred"]).size().reset_index(name="count")
        g["model"], g["scenario"], g["kind"], g["target"] = m, sc.name, sc.kind, sc.target
        g["severity"] = sc.severity
        store_rows.append(g)

    t_eval = time.time()
    for sc in scenarios:
        v_d, c_d, avail, dinfo = apply_scenario(vte, cte, sub["test"], sc, cfg["disturbances"]["seed"])
        if sc.kind == "noise":
            for t in ("vib", "cur"):
                vals = [x for d in dinfo for x in d.get(f"{t}_achieved_snr_db", [])]
                if vals:
                    snr_rows.append({"scenario": sc.name, "modality": t, "target_snr_db": sc.severity,
                                     "achieved_mean": float(np.nanmean(vals)), "achieved_min": float(np.nanmin(vals)),
                                     "achieved_max": float(np.nanmax(vals)),
                                     "n_undefined": int(np.isnan(vals).sum())})
        nv, ncur = _norm_masked(std, v_d, c_d)
        known_state = _known_state(avail)
        F = _features_with_availability(v_d, c_d, avail, fs, edges)
        av_v, av_c = avail[:, 0] > 0, avail[:, 1] > 0
        rf_preds = {}
        for m in ("rf_vib", "rf_cur", "rf_both"):
            p = rf[m].predict_proba(F, av_v, av_c).argmax(1)
            need = {"rf_vib": av_v, "rf_cur": av_c, "rf_both": av_v | av_c}[m]
            rf_preds[m] = np.where(need, p, INSPECT)
        usable, fvq, fcq = qc.check_batch(v_d, c_d, avail)
        vib_changed = sc.kind != "clean" and sc.target in ("vib", "both")
        cur_changed = sc.kind != "clean" and sc.target in ("cur", "both")
        for seed, cx in ctx.items():
            models = cx["models"]
            cache = {}
            uni = cx.setdefault("uni_clean", {})

            def logits_all(m, s, _models=models, _cache=cache, _uni=uni):
                # A unimodal expert reads only its own modality, so its logits do not depend on the
                # state mask, and they equal the clean-input logits whenever the scenario leaves that
                # modality untouched (identical inputs -> identical outputs; pure caching).
                if m in ("cnn_vib", "cnn_cur"):
                    own_changed = vib_changed if m == "cnn_vib" else cur_changed
                    key = (m, "uni")
                    if not own_changed and m in _uni:
                        return _uni[m]
                    if key not in _cache:
                        _cache[key] = predict_logits(_models[m], nv, ncur, state_avail(len(nv), "both"))
                        if sc.kind == "clean":
                            _uni[m] = _cache[key]
                    return _cache[key]
                if (m, s) not in _cache:
                    _cache[(m, s)] = predict_logits(_models[m], nv, ncur, state_avail(len(nv), s))
                return _cache[(m, s)]

            def logits_fn(m, s, idx, _la=logits_all):
                return _la(m, s)[idx]

            preds = dict(rf_preds)
            for m in neural_kinds:
                if m in ("cnn_vib", "cnn_cur"):
                    need = av_v if m == "cnn_vib" else av_c
                    preds[m] = (np.where(need, logits_all(m, "both").argmax(1), INSPECT) if need.any()
                                else np.full(len(avail), INSPECT))
                elif known_state is None:
                    preds[m] = np.full(len(avail), INSPECT)
                else:
                    preds[m] = logits_all(m, known_state).argmax(1)
            sys_out = None
            for name, (vpc, abst) in cx["variants"].items():
                out = decide(vpc, usable, logits_fn, use_abstention=abst)
                preds[name] = out["pred"]
                if name == "sys_full":
                    sys_out = out
            cx["q"].append({"scenario": sc.name, "kind": sc.kind, "target": sc.target, "severity": sc.severity,
                            "vib_flagged": float(1 - usable[:, 0].mean()), "cur_flagged": float(1 - usable[:, 1].mean()),
                            "vib_flags": json.dumps(pd.Series([f for fl in fvq for f in fl]).value_counts().to_dict()),
                            "cur_flags": json.dumps(pd.Series([f for fl in fcq for f in fl]).value_counts().to_dict()),
                            "route_counts": json.dumps(pd.Series(sys_out["route"]).value_counts().to_dict()),
                            "reason_counts": json.dumps(pd.Series(sys_out["reason"]).value_counts().to_dict())})
            cx["conf"].append({"scenario": sc.name, "conf": sys_out["conf"].astype(np.float32),
                               "pred_noabst": preds["sys_no_abstain"].astype(np.int8), "y": yte.astype(np.int8)})
            for m, pr in preds.items():
                add_rows(cx["rows"], m, pr, sc)
        log(f"    evaluated scenario {sc.name} ({time.time() - t_eval:.0f}s elapsed)")
    log(f"  protocol {protocol} fold {fold['fold']}: {len(scenarios)} scenarios x {len(ctx)} seeds evaluated "
        f"in {time.time() - t_eval:.0f}s")
    for seed, cx in ctx.items():
        sd = cx["dir"]
        counts = pd.concat(cx["rows"], ignore_index=True)
        counts["protocol"], counts["fold"], counts["seed"] = protocol, fold["fold"], seed
        counts.to_csv(sd / "counts.csv.gz", index=False)
        pd.DataFrame(cx["q"]).to_csv(sd / "quality_by_scenario.csv", index=False)
        pd.DataFrame(snr_rows).to_csv(sd / "achieved_snr.csv", index=False)
        np.savez_compressed(sd / "confidence.npz", **{f"{r['scenario']}__{k}": r[k] for r in cx["conf"]
                                                      for k in ("conf", "pred_noabst", "y")})
        (sd / "done.json").write_text(json.dumps({"finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                  "n_scenarios": len(scenarios)}))
        log(f"  protocol {protocol} fold {fold['fold']} seed {seed}: evaluation written")


def _norm_masked(std, vib, cur):
    """Normalize; non-finite (undelivered) samples stay NaN and are zeroed inside the model."""
    x = np.concatenate([vib, cur], axis=1)
    with np.errstate(invalid="ignore"):
        z = std.transform(x)
    return z[:, :1], z[:, 1:]


def _known_state(avail):
    a = avail[0]
    if not (avail == a).all():
        raise ValueError("scenario availability must be uniform across windows")
    key = (int(a[0]), int(a[1]))
    for s, v in STATE_AVAIL.items():
        if v == key:
            return s
    return None


def _policy_variants(pc: PolicyConfig, val_logits, yva):
    from ..calibration.temperature import fit_temperature

    def fixed(routes):
        temps = {}
        for s, m in routes.items():
            k = f"{m}@{s}"
            temps[k] = pc.temperatures.get(k) or fit_temperature(val_logits(m, s), yva)
        return PolicyConfig(routes=routes, temperatures=temps, thresholds={s: 0.0 for s in routes})

    return {
        "sys_full": (pc, True),
        "sys_no_abstain": (pc, False),
        "experts_qgate": (fixed({"both": "fusion_std", "vib_only": "cnn_vib", "cur_only": "cnn_cur"}), False),
        "std_qgate": (fixed({"both": "fusion_std", "vib_only": "fusion_std", "cur_only": "fusion_std"}), False),
        "masked_qgate": (fixed({"both": "fusion_masked", "vib_only": "fusion_masked", "cur_only": "fusion_masked"}), False),
    }


def run_all(cfg, stages=ALL_STAGES, folds=None, protocols=None):
    rd = run_dir(cfg)
    snap = rd / "config_snapshot.yaml"
    if snap.exists():
        import yaml
        old = yaml.safe_load(snap.read_text())
        if fingerprint(old) != fingerprint(cfg):
            raise RuntimeError(f"{snap} differs from the current config; use a new run name instead of mixing")
    save_snapshot(cfg, snap)
    log = Logger(rd / (f"train_{'_'.join(protocols)}.log" if protocols else "train.log"))
    import os
    import torch
    torch.set_num_threads(int(os.environ.get("MOTOR_FAULT_THREADS", cfg["neural"]["threads"])))
    log(f"torch threads: {torch.get_num_threads()}")
    store, man, mmeta, splits = prepare(cfg)
    log(f"run {cfg['name']} stages={sorted(stages)}: {len(store.windows)} windows, "
        f"{store.windows_per_recording}/recording, window {store.win} samples @ {store.fs:g} Hz; "
        f"split fingerprint {splits['fingerprint']}")
    for protocol in protocols or cfg["protocols"]:
        for fold in splits["folds"]:
            if folds is not None and fold["fold"] not in folds:
                continue
            run_fold(cfg, store, mmeta, splits, protocol, fold, log, stages=frozenset(stages))
    log(f"stages {sorted(stages)} complete")
