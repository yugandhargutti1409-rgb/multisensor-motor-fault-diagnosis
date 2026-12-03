"""Configuration-aware cache of decimated, aligned recordings and the window index table.

Cache layout (data/cache/<key>/):
    signals.npy      float32 (R, 3, N): channel 0 = vibration_1, 1-2 = phase currents
    recordings.csv   manifest rows in cache order (+ rec_idx)
    meta.json        key inputs, fs, N, excluded recordings
New manifests use a v2 key covering source hashes and exclusion metadata. A provenance sidecar
validates raw contents, preprocessing implementation and cache bytes on reuse. Historical v1 keys
remain addressable, but require an explicit sample-for-sample verification before adoption.
Only deterministic, label-free, per-recording operations are cached (no learned statistics).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import fingerprint
from ..data import paderborn as pb
from ..data.manifest import manifest_fingerprint, source_digest
from .signal import EDGE_TRIM_S, decimate, decimation_factor, window_params, window_starts

CACHE_VERSION = "v1"
PROVENANCE_VERSION = 2
CHANNELS = ("vibration_1", "phase_current_1", "phase_current_2")
VIB_IDX = [0]
CUR_IDX = [1, 2]


def cache_key(manifest: pd.DataFrame, pcfg: dict) -> str:
    # Keep historical paths addressable; their reuse requires a verified sidecar below.
    version = 2 if "source_sha256" in manifest else 1
    return fingerprint({"v": "v2" if version == 2 else CACHE_VERSION,
                        "manifest": manifest_fingerprint(manifest, version),
                        "target_fs": pcfg["target_fs"], "edge": EDGE_TRIM_S, "channels": CHANNELS})


def _provenance(out: Path, man: pd.DataFrame) -> dict:
    from . import signal
    sources = {}
    for r in man.itertuples():
        digest = source_digest(r.source_path)
        if "source_sha256" in man and digest != r.source_sha256:
            raise RuntimeError(f"{r.source_path}: source content changed since the manifest was audited")
        sources[r.recording_id] = digest
    return {"version": PROVENANCE_VERSION, "manifest_v2": manifest_fingerprint(man),
            "preprocessing": {"signal_sha256": source_digest(signal.__file__),
                              "reader_sha256": source_digest(pb.__file__),
                              "edge_trim_s": EDGE_TRIM_S, "channels": list(CHANNELS)},
            "sources": sources, "signals_sha256": source_digest(out / "signals.npy"),
            "recordings_sha256": source_digest(out / "recordings.csv"),
            "meta_sha256": source_digest(out / "meta.json")}


def validate_cache(out: Path, manifest: pd.DataFrame) -> None:
    """Reject changed source bytes, selection metadata, preprocessing or cache contents."""
    path = out / "provenance.json"
    if not path.exists():
        raise RuntimeError(f"{out}: historical cache has no verified provenance. Run "
                           "`python scripts/seal_legacy_cache.py --config <run-config>` once; "
                           "it verifies every kept recording without changing study outputs.")
    recorded = json.loads(path.read_text())
    current = _provenance(out, manifest)
    if current != recorded:
        raise RuntimeError(f"{out}: cache provenance mismatch (data, exclusions, preprocessing or "
                           "cache bytes changed). Audit into a new run/cache; historical caches are preserved.")


def seal_legacy_cache(manifest: pd.DataFrame, pcfg: dict) -> Path:
    """Explicit migration: verify all kept signals against raw data before adding provenance."""
    man = manifest[manifest["included"]].reset_index(drop=True)
    out = Path(pcfg["cache_root"]) / cache_key(man, pcfg)
    if (out / "provenance.json").exists():
        validate_cache(out, man)
        return out
    before = _provenance(out, man)
    meta = json.loads((out / "meta.json").read_text())
    recs = pd.read_csv(out / "recordings.csv")
    unread = ~man["readable"].astype(bool) if "readable" in man else pd.Series(False, index=man.index)
    excluded = unread | ~man["timing_ok"].astype(bool) | (man["nonfinite_vib"] > 0) | (man["nonfinite_cur"] > 0)
    keep = man[~excluded].reset_index(drop=True)
    if manifest_fingerprint(keep) != manifest_fingerprint(recs):
        raise RuntimeError("legacy cache recording metadata differs from the current manifest")
    signals = np.load(out / "signals.npy", mmap_mode="r")
    if len(recs) != len(signals):
        raise RuntimeError("legacy cache recording count mismatch")
    for i, r in enumerate(recs.itertuples()):
        rec = pb.read_recording(r.source_path, strict_rate=False)
        x = decimate(np.concatenate([rec.vibration, rec.current], axis=0), meta["decimation"])
        edge = meta["edge_trim_samples"]
        x = x[:, edge:edge + meta["n_samples"]].astype(np.float32)
        if not rec.timing_ok or not np.array_equal(x, signals[i]):
            raise RuntimeError(f"{r.recording_id}: raw samples do not reproduce the historical cache")
        if i % 200 == 0 or i == len(recs) - 1:
            print(f"verified historical cache {i + 1}/{len(recs)}", flush=True)
    after = _provenance(out, man)
    if before != after:
        raise RuntimeError("data/cache changed during verification; no provenance was written")
    with open(out / "provenance.json", "x", encoding="utf-8") as fh:
        json.dump(after, fh, indent=2)
    return out


def build_cache(manifest: pd.DataFrame, pcfg: dict, progress: bool = True) -> Path:
    man = manifest[manifest["included"]].reset_index(drop=True)
    key = cache_key(man, pcfg)
    out = Path(pcfg["cache_root"]) / key
    if (out / "meta.json").exists():
        validate_cache(out, man)
        if progress:
            print(f"cache hit: {out}")
        return out
    out.mkdir(parents=True, exist_ok=True)
    fs_vals = man["fs"].dropna().unique()
    if len(fs_vals) != 1:
        raise ValueError(f"expected one nominal sampling rate, found {fs_vals}")
    fs_in = float(fs_vals[0])
    q = decimation_factor(fs_in, pcfg["target_fs"])
    fs = fs_in / q
    edge = int(round(EDGE_TRIM_S * fs))
    bad_nf = (man["nonfinite_vib"] > 0) | (man["nonfinite_cur"] > 0)
    unread = ~man["readable"].astype(bool) if "readable" in man else pd.Series(False, index=man.index)
    bad_t = ~man["timing_ok"].astype(bool) & ~unread
    excluded = man[bad_nf | bad_t | unread]
    keep = man.drop(excluded.index).reset_index(drop=True)
    if progress and len(excluded):
        print(f"  excluding {len(excluded)} recordings: {int(unread.sum())} unreadable, {int(bad_nf.sum())} non-finite, "
              f"{int(bad_t.sum())} timing anomalies (timestamp rate off nominal by > tolerance)")
    n_dec = int(keep["n_samples"].min()) // q
    N = n_dec - 2 * edge
    if N <= 0:
        raise ValueError("recordings too short after edge trimming")
    arr = np.lib.format.open_memmap(out / "signals.tmp.npy", mode="w+", dtype=np.float32,
                                    shape=(len(keep), len(CHANNELS), N))
    for i, r in enumerate(keep.itertuples()):
        rec = pb.read_recording(r.source_path, strict_rate=False)
        if not rec.timing_ok:
            raise ValueError(f"{r.source_path}: timing anomaly but listed as usable")
        x = np.concatenate([rec.vibration, rec.current], axis=0)
        y = decimate(x, q)
        arr[i] = y[:, edge: edge + N].astype(np.float32)
        if progress and (i % 200 == 0 or i == len(keep) - 1):
            print(f"  cached {i + 1}/{len(keep)}", flush=True)
    arr.flush()
    del arr
    (out / "signals.tmp.npy").replace(out / "signals.npy")
    keep = keep.copy()
    keep["rec_idx"] = np.arange(len(keep))
    keep.to_csv(out / "recordings.csv", index=False)
    meta = {"key": key, "fs": fs, "fs_in": fs_in, "decimation": q, "n_samples": N,
            "edge_trim_samples": edge, "channels": CHANNELS,
            "excluded_nonfinite": man[bad_nf]["recording_id"].tolist(),
            "excluded_timing_anomaly": man[bad_t]["recording_id"].tolist(),
            "excluded_unreadable": man[unread]["recording_id"].tolist(),
            "discarded_tail_note": "recordings truncated to the shortest decimated length in the manifest"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "provenance.json").write_text(json.dumps(_provenance(out, man), indent=2))
    return out


class WindowStore:
    """Serves aligned (vibration, current) windows from the cache by window-table row."""

    def __init__(self, cache_dir: str | Path, window_s: float, overlap: float):
        self.dir = Path(cache_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.signals = np.load(self.dir / "signals.npy", mmap_mode="r")
        self.recs = pd.read_csv(self.dir / "recordings.csv")
        self.fs = float(self.meta["fs"])
        self.win, self.hop = window_params(self.fs, window_s, overlap)
        starts = window_starts(self.meta["n_samples"], self.win, self.hop)
        if len(starts) == 0:
            raise ValueError("window longer than cached recordings")
        rows = []
        for r in self.recs.itertuples():
            for wi, s in enumerate(starts):
                rows.append((r.rec_idx, wi, int(s)))
        wt = pd.DataFrame(rows, columns=["rec_idx", "window_idx", "start"])
        self.windows = wt.merge(self.recs[["rec_idx", "bearing_id", "recording_id", "condition_id",
                                           "label", "damage_origin"]], on="rec_idx")
        self.windows_per_recording = len(starts)

    def get(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (vib (n,1,W), cur (n,2,W)) float32 for window-table row indices."""
        rows = np.asarray(rows)
        w = self.windows
        ri = w["rec_idx"].to_numpy()[rows]
        st = w["start"].to_numpy()[rows]
        out = np.empty((len(rows), len(CHANNELS), self.win), dtype=np.float32)
        order = np.argsort(ri, kind="stable")  # sequential memmap access
        for k in order:
            out[k] = self.signals[ri[k], :, st[k]: st[k] + self.win]
        return out[:, VIB_IDX], out[:, CUR_IDX]
