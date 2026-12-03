"""Configuration loading, defaults, and fingerprints.

A configuration is a nested dict loaded from YAML and deep-merged over DEFAULTS.
Every stage records the config snapshot and a SHA-256 fingerprint of the parts that
affect its output, so caches and artifacts are traceable.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "name": "unnamed",
    "seed": 0,
    "dataset": {
        "kind": "paderborn",            # paderborn | synthetic
        "raw_root": "data/raw/paderborn/extracted",
        "bearings": None,               # None = all bearings found under raw_root
        "conditions": None,             # None = all four documented settings
        "max_recordings_per_condition": None,  # None = all 20
        "task": "3class",               # 3class (healthy/OR/IR, combined damage excluded) | binary
        "synthetic": {"n_bearings_per_class": 3, "n_recordings": 4, "duration_s": 1.0, "fs": 64000},
    },
    "preprocessing": {
        "target_fs": 16000,             # anti-aliased polyphase decimation from 64 kHz
        "window_s": 0.256,
        "overlap": 0.0,
        "max_train_windows_per_recording": 8,
        "cache_root": "data/cache",
    },
    "splits": {
        "n_outer_folds": 6,
        "val_bearings_per_class": {"healthy": 1, "outer_ring": 2, "inner_ring": 2},
        "heldout_condition": "N09_M07_F10",   # protocol B
    },
    "features": {
        "band_edges_hz": [0, 250, 500, 1000, 2000, 4000, 8000],
    },
    "feature_model": {
        "n_estimators": 300,
        "grid": [
            {"max_depth": None, "max_features": "sqrt"},
            {"max_depth": 12, "max_features": "sqrt"},
            {"max_depth": None, "max_features": 0.3},
            {"max_depth": 12, "max_features": 0.3},
        ],
    },
    "neural": {
        "embed_dim": 64,
        "dropout": 0.3,
        "batch_size": 128,
        "max_epochs": 25,
        "patience": 5,
        "lr_grid": [1e-3],
        "weight_decay": 1e-4,
        "seeds": [0],
        "threads": 8,
        "mask_probs": {"both": 0.5, "vib_missing": 0.25, "cur_missing": 0.25},
        "noise_augmentation": False,     # separate ablation; never on by default
    },
    "policy": {
        "threshold_grid": [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
        "min_coverage": 0.7,
        "cost_error": 1.0,
        "cost_missed_fault_extra": 1.0,
        "cost_inspection": 0.25,
        "conflict_conf": 0.9,
        "quality": {
            "flat_std_rel": 1e-3,
            "max_const_run_frac": 0.05,
            "clip_frac": 0.01,
            "rms_margin": 2.0,
            "rms_quantiles": [0.001, 0.999],
        },
    },
    "disturbances": {
        "seed": 12345,
        "snr_db": [20, 10, 5, 0, -5],
        "dropout_frac": 0.25,
        "clip_levels": [0.5, 0.2],
        "protocol_b_scenarios": ["clean", "vib_missing", "cur_missing"],
    },
    "protocols": ["A", "B"],
    "output_root": "artifacts/runs",
    "benchmark": {"warmup": 20, "iters": 200, "threads": 1},
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path, "r", encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
        cfg = deep_merge(cfg, user)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    _validate(cfg)
    return cfg


def _validate(cfg: dict) -> None:
    mp = cfg["neural"]["mask_probs"]
    s = sum(mp.values())
    if abs(s - 1.0) > 1e-6 or min(mp.values()) < 0:
        raise ValueError(f"neural.mask_probs must be non-negative and sum to 1, got {mp}")
    p = cfg["preprocessing"]
    if not (0 <= p["overlap"] < 1):
        raise ValueError("preprocessing.overlap must be in [0, 1)")
    if cfg["dataset"]["task"] not in ("3class", "binary"):
        raise ValueError("dataset.task must be '3class' or 'binary'")


def fingerprint(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def save_snapshot(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
