"""Metadata manifest: one row per recording with identity, condition, labels, channel availability."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import fingerprint
from . import paderborn as pb

CLASS_NAMES = {"3class": ["healthy", "outer_ring", "inner_ring"], "binary": ["healthy", "faulty"]}


def source_digest(path: str | Path) -> str:
    """SHA-256 of source bytes, streamed to keep large recordings out of memory."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def label_for(location: str, task: str) -> int:
    """Map a fact-sheet damage location to an integer label; -1 = excluded from the task."""
    if task == "3class":
        return {"healthy": 0, "outer_ring": 1, "inner_ring": 2}.get(location, -1)
    if task == "binary":
        return 0 if location == "healthy" else 1
    raise ValueError(task)


def _load_factsheet(bdir: Path):
    code = bdir.name
    pdf, txt = bdir / f"{code}.pdf", bdir / f"{code}.txt"
    if pdf.exists():
        return pb.parse_factsheet_pdf(pdf)
    if txt.exists():  # synthetic fixture only
        return pb.parse_factsheet_text(code, txt.read_text(encoding="utf-8"))
    raise pb.DataFormatError(f"{bdir}: no fact sheet {code}.pdf found; labels cannot be verified")


def build_manifest(cfg: dict, read_signals: bool = True, progress: bool = True) -> pd.DataFrame:
    ds = cfg["dataset"]
    root = Path(ds["raw_root"])
    if not root.exists():
        raise pb.DataFormatError(pb.ACQUISITION_HELP.format(root=root))
    bdirs = sorted(p for p in root.iterdir() if p.is_dir())
    if ds.get("bearings"):
        want = set(ds["bearings"])
        missing = want - {p.name for p in bdirs}
        if missing:
            raise pb.DataFormatError(f"Configured bearings not found: {sorted(missing)}\n"
                                     + pb.ACQUISITION_HELP.format(root=root))
        bdirs = [p for p in bdirs if p.name in want]
    if not bdirs:
        raise pb.DataFormatError(pb.ACQUISITION_HELP.format(root=root))
    conds = ds.get("conditions") or list(pb.CONDITIONS)
    rows = []
    for bi, bdir in enumerate(bdirs):
        fsheet = _load_factsheet(bdir)
        files = sorted(bdir.glob("*.mat"))
        if not files:
            raise pb.DataFormatError(f"{bdir}: no .mat files")
        for f in files:
            cond, code, rep = pb.parse_filename(f.stem)
            if code != bdir.name:
                raise pb.DataFormatError(f"{f}: bearing code {code} differs from folder {bdir.name}")
            if cond not in conds:
                continue
            mx = ds.get("max_recordings_per_condition")
            if mx is not None and rep > mx:
                continue
            row = {
                "bearing_id": code, "recording_id": f.stem, "condition_id": cond, "rep": rep,
                **pb.CONDITIONS[cond],
                "location": fsheet.location, "damage_origin": fsheet.damage_origin,
                "damage_mode": fsheet.mode, "damage_method": fsheet.damage_method,
                "damage_extent": fsheet.extent, "n_damages": fsheet.n_damages,
                "factsheet_components": " ".join(fsheet.components),
                "factsheet_anomalies": "; ".join(fsheet.anomalies),
                "source_path": str(f.as_posix()), "source_sha256": source_digest(f),
            }
            if read_signals:
                try:
                    rec = pb.read_recording(f, strict_rate=False)
                except pb.DataFormatError as e:
                    # File-level defect in the published data (e.g. a MATLAB file scipy cannot
                    # parse). Recorded, never imputed; excluded from the cache with its reason.
                    row.update({"readable": False, "read_error": str(e).split(": ", 1)[-1][:200],
                                "vib_available": False, "cur_available": False, "timing_ok": False,
                                "nonfinite_vib": 0, "nonfinite_cur": 0})
                    rows.append(row)
                    print(f"    UNREADABLE {f.name}: {row['read_error']}", flush=True)
                    continue
                row["readable"], row["read_error"] = True, ""
                row.update({
                    "fs": rec.fs, "n_samples": rec.vibration.shape[1],
                    "duration_s": rec.vibration.shape[1] / rec.fs,
                    "vib_available": True, "cur_available": True,
                    "nonfinite_vib": int((~np.isfinite(rec.vibration)).sum()),
                    "nonfinite_cur": int((~np.isfinite(rec.current)).sum()),
                    "std_vib": float(np.nanstd(rec.vibration)),
                    "std_cur1": float(np.nanstd(rec.current[0])),
                    "std_cur2": float(np.nanstd(rec.current[1])),
                    "t0": float(rec.time[0]), "fs_timestamps": rec.fs_timestamps,
                    "short_step_fraction": rec.short_step_fraction, "timing_ok": rec.timing_ok,
                })
            rows.append(row)
        if progress:
            print(f"  [{bi + 1}/{len(bdirs)}] {bdir.name}: {fsheet.location} ({fsheet.damage_origin})", flush=True)
    df = pd.DataFrame(rows)
    task = ds["task"]
    df["label"] = [label_for(loc, task) for loc in df["location"]]
    df["label_name"] = [CLASS_NAMES[task][l] if l >= 0 else "excluded" for l in df["label"]]
    df["included"] = df["label"] >= 0
    validate_manifest(df)
    return df.sort_values(["bearing_id", "condition_id", "rep"]).reset_index(drop=True)


def validate_manifest(df: pd.DataFrame) -> None:
    req = ["bearing_id", "recording_id", "condition_id", "label", "location", "source_path"]
    for c in req:
        if c not in df.columns:
            raise ValueError(f"manifest missing column {c}")
    if df["recording_id"].duplicated().any():
        raise ValueError("duplicate recording_id in manifest")
    # each bearing has exactly one label
    nl = df.groupby("bearing_id")["label"].nunique()
    if (nl > 1).any():
        raise ValueError(f"bearings with inconsistent labels: {list(nl[nl > 1].index)}")
    # a recording id encodes condition and bearing
    for r in df.itertuples():
        if not r.recording_id.startswith(f"{r.condition_id}_{r.bearing_id}_"):
            raise ValueError(f"recording {r.recording_id} inconsistent with metadata")


def manifest_fingerprint(df: pd.DataFrame, version: int = 2) -> str:
    """v1 reproduces historical identities; v2 also covers source and exclusion metadata."""
    if version not in (1, 2):
        raise ValueError(f"unsupported manifest fingerprint version {version}")
    cols = ["bearing_id", "recording_id", "condition_id", "label", "n_samples"]
    if version == 2:
        cols += ["source_path", "source_sha256", "included", "fs", "readable", "timing_ok",
                 "vib_available", "cur_available", "nonfinite_vib", "nonfinite_cur", "damage_origin"]
    cols = [c for c in cols if c in df.columns]
    return fingerprint(df[cols].astype(str).values.tolist())


def save_manifest(df: pd.DataFrame, out_dir: Path, task: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "manifest.csv", index=False)
    meta = {"fingerprint": manifest_fingerprint(df), "fingerprint_version": 2, "n_recordings": len(df),
            "class_names": CLASS_NAMES[task], "task": task}
    (out_dir / "manifest_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_manifest(out_dir: Path) -> tuple[pd.DataFrame, dict]:
    p = Path(out_dir) / "manifest.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; run `python -m motor_fault audit-data --config ...` first")
    df = pd.read_csv(p)
    meta = json.loads((Path(out_dir) / "manifest_meta.json").read_text())
    validate_manifest(df)
    if manifest_fingerprint(df, meta.get("fingerprint_version", 1)) != meta["fingerprint"]:
        raise ValueError(f"{p}: manifest fingerprint mismatch; refusing to reuse this run")
    return df, meta
