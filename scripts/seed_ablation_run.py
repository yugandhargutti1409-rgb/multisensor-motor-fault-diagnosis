"""Prepare a bounded ablation run that REUSES checkpoints of an existing run whose training and
checkpoint-selection rule are unchanged under the ablation config, so that only the models whose
selection objective changes are retrained.

Used for the matched checkpoint-selection ablation (configs/ablation_matched_selection*.yaml):
  * all_states : fusion_std is retrained with the masked model's objective (mean validation macro-F1
                 over both / vibration-only / current-only); cnn_vib, cnn_cur, fusion_masked are
                 reused because their selection rule is identical under both configs.
  * clean_only : fusion_masked is retrained with the standard model's objective (both-present only);
                 cnn_vib, cnn_cur, fusion_std are reused.

Refuses to reuse a model whose selection states differ between the two configs, and refuses unless
the data/preprocessing/split/training settings that determine the reused checkpoints are identical.
Copies (never moves) manifest, splits, RF models and reused checkpoints; records provenance in
<run>/reused_from.json. Reused checkpoints keep their ORIGINAL metadata (config fingerprint of the
source run), which is the honest provenance of those weights.

usage:
  python scripts/seed_ablation_run.py --config configs/ablation_matched_selection.yaml --source artifacts/runs/full
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

from motor_fault.config import fingerprint, load_config
from motor_fault.evaluation.experiment import NEURAL, run_dir
from motor_fault.training.neural import selection_states

# settings that must match for a reused checkpoint to be the checkpoint the ablation would train
MUST_MATCH = ["seed", "dataset", "preprocessing", "splits", "features", "feature_model"]
NEURAL_MUST_MATCH = ["max_epochs", "patience", "seeds", "lr_grid", "batch_size", "weight_decay", "dropout",
                     "embed_dim", "mask_probs"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--source", default="artifacts/runs/full")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    src = Path(a.source)
    old = yaml.safe_load((src / "config_snapshot.yaml").read_text())
    for k in MUST_MATCH:
        if fingerprint(old.get(k)) != fingerprint(cfg.get(k)):
            raise SystemExit(f"refusing: config section '{k}' differs from the source run")
    for k in NEURAL_MUST_MATCH:
        if old["neural"].get(k) != cfg["neural"].get(k):
            raise SystemExit(f"refusing: neural.{k} differs from the source run ({old['neural'].get(k)} vs {cfg['neural'].get(k)})")
    new_rule = cfg["neural"].get("checkpoint_selection", "default")
    old_rule = old["neural"].get("checkpoint_selection", "default")
    reuse = [m for m in NEURAL if selection_states(m, new_rule) == selection_states(m, old_rule)]
    retrain = [m for m in NEURAL if m not in reuse]
    dst = run_dir(cfg)
    if any(dst.glob("protocol_*/fold_*/seed_*/done.json")):
        raise SystemExit(f"refusing: {dst} already has finished units")
    plan = []
    for f in ("data/manifest.csv", "data/manifest_meta.json", "data/audit.json", "splits.json"):
        if (src / f).exists():
            plan.append((src / f, dst / f))
    for prot in cfg["protocols"]:
        for fd in sorted((src / f"protocol_{prot}").glob("fold_*")):
            for f in ("rf_models.pkl", "rf_search.json"):
                if (fd / f).exists():
                    plan.append((fd / f, dst / f"protocol_{prot}" / fd.name / f))
            for seed in cfg["neural"]["seeds"]:
                for m in reuse:
                    ck = fd / f"seed_{seed}" / f"{m}.pt"
                    if not ck.exists():
                        raise SystemExit(f"missing source checkpoint {ck}")
                    plan.append((ck, dst / f"protocol_{prot}" / fd.name / f"seed_{seed}" / f"{m}.pt"))
    print(f"selection rule {old_rule!r} -> {new_rule!r}; reuse {reuse}; retrain {retrain}; {len(plan)} files to copy")
    if a.dry_run:
        return
    for s, d in plan:
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
    (dst / "reused_from.json").write_text(json.dumps({
        "source_run": str(src), "source_config_fingerprint": fingerprint(old), "source_selection_rule": old_rule,
        "ablation_selection_rule": new_rule, "reused_models": reuse, "retrained_models": retrain,
        "files": [str(d.relative_to(dst)) for _, d in plan]}, indent=2))
    print(f"seeded {dst}")


if __name__ == "__main__":
    main()
