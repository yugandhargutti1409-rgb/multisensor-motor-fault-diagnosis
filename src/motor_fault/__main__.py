"""Command-line interface:  python -m motor_fault <command> --config configs/<file>.yaml

  audit-data  build the verified manifest + audit tables (synthetic kind: writes the fixture first)
  prepare     decimate/align recordings into the config-keyed cache and write group splits
  train       fit feature baselines and CNNs for every protocol x fold x seed (resumable)
  calibrate   fit temperatures, routes, thresholds, conflict switch on VALIDATION; freeze policy
  evaluate    apply simulated disturbances to TEST windows, evaluate raw models + policies
  run         train + calibrate + evaluate
  benchmark   parameter counts, sizes, latency, memory of models and the fallback bundle
  predict     single-recording inference (.mat in the Paderborn layout) -> JSON
  report      aggregate saved outputs into reports/<run name>/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import load_config


def _cfg(a):
    return load_config(a.config)


def cmd_audit(a):
    from .data.audit import audit
    from .evaluation.experiment import run_dir
    cfg = _cfg(a)
    out = run_dir(cfg) / "data"
    rec = audit(cfg, out)
    rep = Path("reports") / cfg["name"]
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "audit_tables.md").write_text((out / "audit_tables.md").read_text(encoding="utf-8"), encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("dataset_kind", "n_bearings", "n_recordings", "bearings_by_label",
                                          "fs_values", "recordings_with_nonfinite")}, indent=2, default=str))
    print(f"manifest + audit written to {out}")


def cmd_prepare(a):
    from .evaluation.experiment import prepare
    store, man, mmeta, splits = prepare(_cfg(a))
    print(f"cache {store.dir}: {len(store.recs)} recordings, {len(store.windows)} windows "
          f"({store.windows_per_recording}/recording, {store.win} samples @ {store.fs:g} Hz)")
    for f in splits["folds"]:
        print(f"  fold {f['fold']}: test={f['test']} val={f['val']} n_train_bearings={len(f['train'])}")
    print(f"split fingerprint {splits['fingerprint']}")


def _stages(a, stages):
    from .evaluation.experiment import run_all
    folds = [int(x) for x in a.folds.split(",")] if a.folds else None
    prots = a.protocols.split(",") if a.protocols else None
    run_all(_cfg(a), stages=frozenset(stages), folds=folds, protocols=prots)


def cmd_benchmark(a):
    from .evaluation.benchmark import run_benchmark
    from .evaluation.experiment import run_dir
    cfg = _cfg(a)
    rd = run_dir(cfg)
    out = Path(a.out) if a.out else rd / "benchmark.json"
    if out.exists() and not a.overwrite:
        raise SystemExit(f"refusing to overwrite {out} (historical measurement); pass --out <new path> or --overwrite")
    res = run_benchmark(rd, cfg, a.protocol, a.fold, a.seed, None)
    import hashlib
    from .config import fingerprint
    from .inference.bundle import Bundle
    files = Bundle(rd, a.protocol, a.fold, a.seed).files()
    res["provenance"] = {
        "config_path": a.config, "config_fingerprint": fingerprint(cfg), "run_dir": str(rd),
        "unit": {"protocol": a.protocol, "fold": a.fold, "seed": a.seed},
        "bundle_files": {str(f): hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        "inference_path": "corrected input contract (edge trim, integer decimation check, min_raw_samples input)",
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({m: {"params": v["trainable_params"], "median_ms": round(v["latency_batch1"]["median_ms"], 3)}
                      for m, v in res["models"].items()}, indent=2))
    print("bundle end-to-end median ms:", round(res["bundle"]["end_to_end_both_sensors"]["median_ms"], 3))
    print(f"written {out}")


def cmd_predict(a):
    from .data.paderborn import read_recording
    from .evaluation.experiment import run_dir
    from .inference.bundle import Bundle, InputContractError
    cfg = _cfg(a)
    b = Bundle(run_dir(cfg), a.protocol, a.fold, a.seed)
    rec = read_recording(a.mat)
    try:
        r = b.predict_recording(rec.vibration, rec.current, rec.fs,
                                drop_vibration=a.drop_vibration, drop_current=a.drop_current)
    except InputContractError as e:  # structurally unusable request: actionable message, exit code 2
        print(f"input error: {e}", file=sys.stderr)
        return 2
    res = r["windows"]
    out = {"recording": rec.recording_id, "simulated_drop": {"vibration": a.drop_vibration, "current": a.drop_current},
           "summary": r["summary"], "windows": res if a.all_windows else res[:3]}
    sp = run_dir(cfg) / "splits.json"
    if sp.exists():  # say whether this bearing was seen by the bundle's training/validation
        fold = json.loads(sp.read_text())["folds"][a.fold]
        bearing = rec.recording_id.split("_")[3]
        role = next((k for k in ("train", "val", "test") if bearing in fold[k]), "not in this run")
        out["bundle_split_role_of_bearing"] = role
        if role in ("train", "val"):
            print(f"WARNING: bearing {bearing} was in the {role} split of fold {a.fold}; "
                  "this prediction is not held-out evidence", file=sys.stderr)
    txt = json.dumps(out, indent=2, default=str)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


def cmd_report(a):
    from .evaluation.experiment import run_dir
    from .reporting.report import build_report
    cfg = _cfg(a)
    out = Path(a.out) if a.out else Path("reports") / cfg["name"]
    old = out / "results.md"
    if old.exists() and "Between-fold SD" not in old.read_text(encoding="utf-8") and not a.overwrite:
        # a report generated with the pre-correction metric definitions is kept for comparison
        print(f"refusing to overwrite {out}: it holds a report made with the original (pre-correction) "
              "definitions; use --out <new dir> or --overwrite", file=sys.stderr)
        return 2
    r = build_report(run_dir(cfg), out)
    print(f"report written to {r['out_dir']} ({len(r['figures'])} figures)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="motor_fault", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, extra=None):
        s = sub.add_parser(name)
        s.add_argument("--config", required=True)
        if extra:
            extra(s)
        s.set_defaults(fn=fn)
        return s

    def stage_args(s):
        s.add_argument("--folds", default=None, help="comma-separated outer folds (default all)")
        s.add_argument("--protocols", default=None, help="comma-separated, e.g. A or A,B")

    def unit_args(s):
        s.add_argument("--protocol", default="A")
        s.add_argument("--fold", type=int, default=0)
        s.add_argument("--seed", type=int, default=0)

    add("audit-data", cmd_audit)
    add("prepare", cmd_prepare)
    add("train", lambda a: _stages(a, {"train"}), stage_args)
    add("calibrate", lambda a: _stages(a, {"calibrate"}), stage_args)
    add("evaluate", lambda a: _stages(a, {"evaluate"}), stage_args)
    add("run", lambda a: _stages(a, {"train", "calibrate", "evaluate"}), stage_args)
    def bench_args(s):
        unit_args(s)
        s.add_argument("--out", default=None, help="output JSON (default <run>/benchmark.json; never overwritten without --overwrite)")
        s.add_argument("--overwrite", action="store_true")

    add("benchmark", cmd_benchmark, bench_args)

    def pred_args(s):
        unit_args(s)
        s.add_argument("--mat", required=True)
        s.add_argument("--drop-vibration", action="store_true", help="simulate vibration sensor not delivered")
        s.add_argument("--drop-current", action="store_true", help="simulate current sensor not delivered")
        s.add_argument("--all-windows", action="store_true")
        s.add_argument("--out", default=None)

    add("predict", cmd_predict, pred_args)
    def report_args(s):
        s.add_argument("--out", default=None, help="output directory (default reports/<run name>)")
        s.add_argument("--overwrite", action="store_true", help="allow replacing a pre-correction report")

    add("report", cmd_report, report_args)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
