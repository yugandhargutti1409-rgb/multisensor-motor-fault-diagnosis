"""Data audit: manifest construction plus machine-readable and Markdown audit tables."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .manifest import build_manifest, save_manifest
from .synthetic import write_synthetic_dataset


def audit(cfg: dict, out_dir: Path) -> dict:
    ds = cfg["dataset"]
    if ds["kind"] == "synthetic":
        s = ds["synthetic"]
        write_synthetic_dataset(ds["raw_root"], s["n_bearings_per_class"], s["n_recordings"], s["duration_s"], s["fs"])
    man = build_manifest(cfg)
    meta = save_manifest(man, out_dir, ds["task"])
    bearings = man.groupby("bearing_id").agg(
        location=("location", "first"), origin=("damage_origin", "first"), method=("damage_method", "first"),
        extent=("damage_extent", "first"), label=("label_name", "first"), n_recordings=("recording_id", "size"),
        conditions=("condition_id", "nunique")).reset_index()
    rec = {
        "dataset_kind": ds["kind"],
        "manifest_fingerprint": meta["fingerprint"],
        "n_bearings": int(man["bearing_id"].nunique()),
        "n_recordings": int(len(man)),
        "bearings_by_label": bearings.groupby("label").size().to_dict(),
        "bearings_by_location_origin": bearings.groupby(["location", "origin"]).size().rename("n").reset_index().to_dict("records"),
        "recordings_by_label": man.groupby("label_name").size().to_dict(),
        "recordings_by_condition": man.groupby("condition_id").size().to_dict(),
        "fs_values": sorted(man["fs"].round(3).unique().tolist()),
        "fs_timestamps": {"min": float(man["fs_timestamps"].min()), "max": float(man["fs_timestamps"].max()),
                          "median": float(man["fs_timestamps"].median())},
        "n_samples": {"min": int(man["n_samples"].min()), "max": int(man["n_samples"].max()),
                      "median": float(man["n_samples"].median())},
        "duration_s": {"min": float(man["duration_s"].min()), "max": float(man["duration_s"].max())},
        "recordings_with_nonfinite": int(((man["nonfinite_vib"] > 0) | (man["nonfinite_cur"] > 0)).sum()),
        "recordings_with_zero_std": int(((man["std_vib"] == 0) | (man["std_cur1"] == 0) | (man["std_cur2"] == 0)).sum()),
        "missing_recordings": _missing(man),
        "unreadable_files": man.loc[~man["readable"].astype(bool), ["recording_id", "read_error"]].to_dict("records"),
        "timing_anomalies": man.loc[man["readable"].astype(bool) & ~man["timing_ok"].astype(bool), ["recording_id", "n_samples", "fs_timestamps",
                                                                     "short_step_fraction"]].to_dict("records"),
        "timing_anomalies_by_bearing": man.loc[man["readable"].astype(bool) & ~man["timing_ok"].astype(bool)].groupby("bearing_id").size().to_dict(),
        "short_step_fraction": {"median": float(man["short_step_fraction"].median()),
                                "max": float(man["short_step_fraction"].max())},
    }
    (out_dir / "audit.json").write_text(json.dumps(rec, indent=2, default=str))
    bearings.to_csv(out_dir / "bearings.csv", index=False)
    md = ["# Data audit tables (generated)", "", f"Dataset kind: **{ds['kind']}**  ",
          f"Manifest fingerprint: `{meta['fingerprint']}`", "",
          "## Bearings", "", bearings.to_markdown(index=False) if _has_tabulate() else bearings.to_string(index=False), "",
          "## Summary", "", "```json", json.dumps(rec, indent=2, default=str), "```"]
    (out_dir / "audit_tables.md").write_text("\n".join(md), encoding="utf-8")
    return rec


def _missing(man: pd.DataFrame) -> list:
    out = []
    reps = man.groupby(["bearing_id", "condition_id"])["rep"].apply(set)
    full = set(range(1, int(man["rep"].max()) + 1))
    for (b, c), s in reps.items():
        if s != full:
            out.append({"bearing": b, "condition": c, "missing_reps": sorted(full - s)})
    return out


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
