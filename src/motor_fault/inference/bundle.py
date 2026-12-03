"""Deployable fallback bundle: standardizer + quality checker + frozen policy + expert models.

The bundle is loaded from one (protocol, fold, seed) unit of a run. It therefore reflects a
model trained WITHOUT that fold's test bearings; it is a research artifact, not a product.

Input contract (``predict_windows``)
------------------------------------
* ``vib``: ``None`` (sensor not delivered) or an array of shape ``(n, 1, L)``;
  ``cur``: ``None`` or ``(n, 2, L)``. Physical units, already at the bundle's ``target_fs``
  (16 kHz in the studied runs); ``L`` = bundle window length (4096 samples).
* STRUCTURAL errors raise :class:`InputContractError` (a ``ValueError``) before anything is
  combined, because no per-window answer could be attributed safely: wrong number of
  dimensions, wrong channel count, non-numeric data, two delivered modalities with different
  batch sizes (never truncated or re-aligned), an availability vector of the wrong length, or an
  ``n_requests`` that contradicts the delivered batch size.
* SENSOR-DATA defects of one delivered modality are NOT errors: a window length different from
  ``L`` is flagged ``bad_length`` (an empty window, ``L = 0``, is flagged ``unavailable``);
  NaN/Inf samples are flagged ``nonfinite``; the other quality checks run as before. A flagged
  modality is excluded from routing, so a usable remaining modality is still used. A rejected
  length is replaced by a NaN placeholder of shape ``(n, C, L)``; the models never read it (the
  policy only routes to models whose inputs are usable, and absent inputs are zeroed with
  ``torch.where`` inside the models).
* ``n_requests`` must be a nonnegative integer (booleans, strings and floats are rejected).
  Batch size ``n`` is taken from the delivered modalities. If neither is delivered, ``n_requests``
  gives the number of results (default 1); each is ``status = "inspection_required"`` with
  ``reason = "no_usable_sensor"``. ``n = 0`` returns ``[]``.
* ``vib_available`` / ``cur_available``: bool or a length-``n`` boolean array (known availability,
  e.g. from a sensor-health signal). ``False`` marks the modality unavailable regardless of data.
* Valid, correctly shaped inputs give the same predictions as before this contract was
  introduced (see ``artifacts/corrections/bundle_reference_compare.json``).

Raw recordings (``windows_from_raw`` / ``predict_recording``)
------------------------------------------------------------
* ``vib64`` ``(1, N)`` (or ``(N,)``) and ``cur64`` ``(2, N)`` on one synchronous time axis (equal
  ``N``) at ``fs_in``. ``fs_in / target_fs`` must be an integer (the training cache's rule,
  :func:`decimation_factor`); otherwise :class:`InputContractError`. No rational resampling is
  implemented. Only 64 kHz input was used in the study; other integer ratios use the same filter
  design but were not validated.
* Same steps as the training cache: anti-aliased decimation per modality (``resample_poly`` acts
  on each channel independently, so this equals decimating the stacked channels), then
  ``EDGE_TRIM_S`` (10 ms) trimmed at both ends, then non-overlapping windows from the first
  trimmed sample. Necessary difference: the training cache also truncated every recording to the
  shortest recording of the study (15 windows); inference keeps every complete window.
* A recording too short for one window after trimming raises :class:`ShortRecordingError` from
  ``windows_from_raw`` (message gives the minimum length); ``predict_recording`` (used by the CLI)
  returns a structured result with ``recording_status = "inspection_required"`` and
  ``reason = "recording_too_short"`` instead.
* A modality whose raw samples contain NaN/Inf is not filtered (that would smear the defect);
  its windows are all-NaN so the quality layer flags it ``nonfinite`` and the other modality is
  still used.
"""
from __future__ import annotations

import json
from numbers import Integral
from pathlib import Path

import numpy as np
import torch

from ..calibration.temperature import calibrated_probs  # noqa: F401  (re-exported for callers)
from ..config import fingerprint
from ..policy.quality import QualityChecker
from ..policy.router import INSPECT, PolicyConfig, decide
from ..preprocessing.normalize import ChannelStandardizer
from ..preprocessing.signal import EDGE_TRIM_S, decimate, decimation_factor, window_params, window_starts
from ..training.neural import load_checkpoint, state_avail

MODEL_FILES = ["cnn_vib", "cnn_cur", "fusion_std", "fusion_masked"]
N_CHANNELS = {"vibration": 1, "current": 2}


class InputContractError(ValueError):
    """Structurally invalid request: no per-window result can be attributed safely."""


class ShortRecordingError(InputContractError):
    """Recording shorter than one analysis window after decimation and edge trimming."""


def _as_modality(x, name: str):
    """Validate the structure of one modality; returns (float32 array or None, batch size or None)."""
    if x is None:
        return None, None
    try:
        a = np.asarray(x, dtype=np.float32)
    except (TypeError, ValueError) as e:
        raise InputContractError(f"{name}: not numeric ({e})") from e
    if a.ndim != 3:
        raise InputContractError(f"{name}: expected shape (n, {N_CHANNELS[name]}, L), got {a.shape}")
    if a.shape[1] != N_CHANNELS[name]:
        raise InputContractError(f"{name}: expected {N_CHANNELS[name]} channel(s), got {a.shape[1]} (shape {a.shape})")
    return a, a.shape[0]


def _avail_vector(flag, n: int, name: str) -> np.ndarray:
    f = np.asarray(flag, dtype=bool)
    if f.ndim == 0:
        return np.full(n, bool(f))
    if f.shape != (n,):
        raise InputContractError(f"{name}_available: expected a bool or shape ({n},), got shape {f.shape}")
    return f


class Bundle:
    def __init__(self, run_dir: str | Path, protocol="A", fold=0, seed=0, models=None):
        self.root = Path(run_dir)
        fd = self.root / f"protocol_{protocol}" / f"fold_{fold}"
        sd = fd / f"seed_{seed}"
        self.std = ChannelStandardizer.from_state(json.loads((fd / "standardizer.json").read_text()))
        self.qc = QualityChecker.from_state(json.loads((fd / "quality.json").read_text()))
        self.policy = PolicyConfig.from_dict(json.loads((sd / "policy.json").read_text()))
        need = set(self.policy.routes.values())
        if self.policy.conflict_enabled:
            need |= {"cnn_vib", "cnn_cur"}
        self.models, self.meta = {}, {}
        for m in (models or sorted(need)):
            self.models[m], self.meta[m] = load_checkpoint(sd / f"{m}.pt")
        any_meta = next(iter(self.meta.values()))
        self.class_names = any_meta["class_names"]
        snap = self.root / "config_snapshot.yaml"
        import yaml
        self.cfg = yaml.safe_load(snap.read_text())
        p = self.cfg["preprocessing"]
        self.fs = float(p["target_fs"])
        self.win, self.hop = window_params(self.fs, p["window_s"], p["overlap"])
        self.version = {"policy": self.policy.version, "run": self.cfg["name"], "protocol": protocol, "fold": fold,
                        "seed": seed, "config_fingerprint": fingerprint(self.cfg),
                        "split_fingerprint": any_meta["split_fingerprint"],
                        "model_source_config_fingerprints": {
                            m: meta["config_fingerprint"] for m, meta in self.meta.items()}}

    def files(self) -> list[Path]:
        fd = self.root / f"protocol_{self.version['protocol']}" / f"fold_{self.version['fold']}"
        sd = fd / f"seed_{self.version['seed']}"
        return [sd / f"{m}.pt" for m in self.models] + [fd / "standardizer.json", fd / "quality.json", sd / "policy.json"]

    # ------------------------------------------------------------------ window-level inference
    @torch.no_grad()
    def predict_windows(self, vib: np.ndarray | None, cur: np.ndarray | None,
                        vib_available=True, cur_available=True, n_requests: int | None = None) -> list[dict]:
        """vib (n,1,L), cur (n,2,L) in physical units at target_fs; None = sensor not delivered.
        See the module docstring for the full input contract."""
        v_in, nv = _as_modality(vib, "vibration")
        c_in, nc = _as_modality(cur, "current")
        if n_requests is not None:
            if isinstance(n_requests, (bool, np.bool_)) or not isinstance(n_requests, Integral) or n_requests < 0:
                raise InputContractError("n_requests must be a nonnegative integer")
            n_requests = int(n_requests)
        sizes = {k: m for k, m in (("vibration", nv), ("current", nc)) if m is not None}
        if len(set(sizes.values())) > 1:
            raise InputContractError(f"batch sizes differ between modalities {sizes}; windows cannot be paired "
                                     "(nothing is truncated or re-aligned)")
        if sizes:
            n = next(iter(sizes.values()))
            if n_requests is not None and n_requests != n:
                raise InputContractError(f"n_requests={n_requests} contradicts the delivered batch size {n}")
        else:
            n = 1 if n_requests is None else n_requests
        if n == 0:
            return []
        L = self.win
        va = _avail_vector(vib_available, n, "vib")
        ca = _avail_vector(cur_available, n, "cur")
        length_flag = {}

        def prepared(a, name):
            if a is None:
                return np.full((n, N_CHANNELS[name], L), np.nan, np.float32)
            if a.shape[2] != L:  # sensor-data defect of this modality only
                length_flag[name] = ["bad_length"] if a.shape[2] > 0 else ["unavailable"]
                return np.full((n, N_CHANNELS[name], L), np.nan, np.float32)
            return a
        v = prepared(v_in, "vibration")
        c = prepared(c_in, "current")
        avail = np.zeros((n, 2), np.float32)
        avail[:, 0] = (v_in is not None) & va
        avail[:, 1] = (c_in is not None) & ca
        usable, fv, fc = self.qc.check_batch(v, c, avail)
        for i in range(n):  # the length flag replaces the placeholder's 'nonfinite' flag
            if "vibration" in length_flag and avail[i, 0]:
                fv[i], usable[i, 0] = list(length_flag["vibration"]), False
            if "current" in length_flag and avail[i, 1]:
                fc[i], usable[i, 1] = list(length_flag["current"]), False
        with np.errstate(invalid="ignore"):
            z = self.std.transform(np.concatenate([v, c], axis=1).astype(np.float32))
        zv, zc = z[:, :1], z[:, 1:]
        cache = {}

        def logits_fn(m, s, idx):
            if (m, s) not in cache:
                mdl = self.models[m]
                cache[(m, s)] = mdl(torch.from_numpy(zv), torch.from_numpy(zc), torch.from_numpy(state_avail(n, s))).numpy()
            return cache[(m, s)][idx]

        out = decide(self.policy, usable, logits_fn)
        res = []
        for i in range(n):
            ok = out["pred"][i] != INSPECT
            probs = out["probs"][i] if out["probs"] is not None and not np.isnan(out["probs"][i]).any() else None
            res.append({
                "status": "prediction" if ok else "inspection_required",
                "predicted_class": self.class_names[out["pred"][i]] if ok else None,
                "class_probabilities": dict(zip(self.class_names, map(float, probs))) if probs is not None else None,
                "route": out["route"][i],
                "sensor_availability": {"vibration": bool(avail[i, 0]), "current": bool(avail[i, 1])},
                "sensor_quality_flags": {"vibration": fv[i], "current": fc[i]},
                "usable_state": out["state"][i],
                "confidence": None if np.isnan(out["conf"][i]) else float(out["conf"][i]),
                "confidence_measure": "max temperature-scaled softmax (validation-fitted T); not a guarantee",
                "reason": out["reason"][i],
                "version": self.version,
            })
        return res

    # ------------------------------------------------------------------ raw-recording inference
    def min_raw_samples(self, fs_in: float) -> int:
        """Smallest raw length (samples at fs_in) that yields one window after decimation and trimming."""
        q = decimation_factor(fs_in, self.fs)
        edge = int(round(EDGE_TRIM_S * self.fs))
        # resample_poly produces ceil(N / q) output samples.
        return (self.win + 2 * edge - 1) * q + 1

    def _rate(self, fs_in) -> tuple[float, int]:
        try:
            fs_in = float(fs_in)
        except (TypeError, ValueError) as e:
            raise InputContractError(f"fs_in must be a number, got {fs_in!r}") from e
        if not np.isfinite(fs_in) or fs_in <= 0:
            raise InputContractError(f"fs_in must be a positive finite number, got {fs_in}")
        try:
            return fs_in, decimation_factor(fs_in, self.fs)
        except ValueError as e:
            raise InputContractError(f"unsupported sampling rate {fs_in:g} Hz ({e}); resample to an integer multiple "
                                     f"of {self.fs:g} Hz first (rational resampling is not implemented)") from e

    def windows_from_raw(self, vib64: np.ndarray | None, cur64: np.ndarray | None, fs_in: float):
        """Raw synchronous recording -> (vib windows (n,1,L) or None, cur windows (n,2,L) or None).
        Same decimation, 10 ms edge trim and window grid as the training cache."""
        fs_in, q = self._rate(fs_in)
        raw = {}
        for name, x in (("vibration", vib64), ("current", cur64)):
            if x is None:
                continue
            a = np.asarray(x, dtype=np.float64)
            if a.ndim == 1 and N_CHANNELS[name] == 1:
                a = a[None, :]
            if a.ndim != 2 or a.shape[0] != N_CHANNELS[name]:
                raise InputContractError(f"{name}: expected raw shape ({N_CHANNELS[name]}, N), got {a.shape}")
            raw[name] = a
        if not raw:
            raise InputContractError("no raw signal delivered; use predict_windows(None, None, n_requests=...)")
        lens = {k: a.shape[1] for k, a in raw.items()}
        if len(set(lens.values())) > 1:
            raise InputContractError(f"raw modalities have different lengths {lens}; they must share one synchronous time axis")
        N = next(iter(lens.values()))
        need = self.min_raw_samples(fs_in)
        if N < need:
            raise ShortRecordingError(f"recording has {N} samples at {fs_in:g} Hz; at least {need} are needed for one "
                                      f"{self.win}-sample window at {self.fs:g} Hz after trimming "
                                      f"{EDGE_TRIM_S * 1000:g} ms at each end")
        edge = int(round(EDGE_TRIM_S * self.fs))
        n_dec = -(-N // q)  # resample_poly output length for down-sampling by q
        out = {}
        for name, a in raw.items():
            if np.all(np.isfinite(a)):
                y = decimate(a, q).astype(np.float32)
            else:
                y = np.full((a.shape[0], n_dec), np.nan, np.float32)
            y = y[:, edge: y.shape[1] - edge]
            st = window_starts(y.shape[1], self.win, self.hop)
            out[name] = np.stack([y[:, s:s + self.win] for s in st]).astype(np.float32)
        return out.get("vibration"), out.get("current")

    def predict_recording(self, vib64, cur64, fs_in: float, drop_vibration=False, drop_current=False) -> dict:
        """Whole-recording inference (used by the CLI): {"summary": ..., "windows": [...]}.
        drop_* treats that modality as not delivered (simulated). With both dropped, the number of
        results equals the number of windows the recording would yield (all inspection_required)."""
        try:
            fs_in, _ = self._rate(fs_in)
            v_raw = None if drop_vibration else vib64
            c_raw = None if drop_current else cur64
            if v_raw is None and c_raw is None:
                ref = vib64 if vib64 is not None else cur64
                if ref is None:
                    raise InputContractError("no raw signal delivered and no recording length to infer a request count")
                wv, _ = self.windows_from_raw(np.zeros(np.asarray(ref).shape[-1]), None, fs_in)
                res = self.predict_windows(None, None, n_requests=len(wv))
            else:
                wv, wc = self.windows_from_raw(v_raw, c_raw, fs_in)
                res = self.predict_windows(wv, wc)
        except ShortRecordingError as e:
            summ = summarize_recording([])
            summ.update({"reason": "recording_too_short", "detail": str(e)})
            return {"summary": summ, "windows": []}
        return {"summary": summarize_recording(res), "windows": res}


def summarize_recording(res: list[dict]) -> dict:
    acc = [r["predicted_class"] for r in res if r["status"] == "prediction"]
    out = {"n_windows": len(res), "n_accepted": len(acc), "n_inspection": len(res) - len(acc)}
    if acc:
        vals, cnt = np.unique(acc, return_counts=True)
        out["majority_class_of_accepted_windows"] = str(vals[np.argmax(cnt)])
        out["vote_counts"] = dict(zip(map(str, vals), map(int, cnt)))
    else:
        out["majority_class_of_accepted_windows"] = None
    out["recording_status"] = "prediction" if len(acc) > len(res) / 2 else "inspection_required"
    if not res:
        out["reason"] = "no_windows"
    return out
