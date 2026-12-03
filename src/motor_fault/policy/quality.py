"""Observable sensor-quality checks (no access to labels or to simulated-disturbance metadata).

Per modality window (physical units), flags:
  unavailable      : modality not delivered (known availability = 0) or empty array
  bad_length       : length differs from the expected window length
  nonfinite        : any NaN/Inf sample
  flatline         : std < flat_std_rel * (median training std of the channel)
  constant_run     : longest run of identical consecutive samples > max_const_run_frac * L
                     (catches frozen segments / zero-filled drop-outs)
  clipping         : fraction of samples within 1e-9*range of the window max or min > clip_frac
  rms_out_of_range : RMS outside [q_lo / margin, q_hi * margin] of TRAINING-window RMS quantiles
Thresholds are fitted on training windows only. Their false-flag rate is measured on clean
validation windows and reported. These checks cannot detect moderate additive noise or other
degradations that keep the signal statistically plausible ("undetected degradation").
"""
from __future__ import annotations

import numpy as np


def _longest_const_run(x: np.ndarray) -> int:
    """x: (L,) -> length of the longest run of exactly equal consecutive samples."""
    if x.size == 0:
        return 0
    change = np.flatnonzero(np.diff(x) != 0)
    bounds = np.concatenate([[-1], change, [x.size - 1]])
    return int(np.max(np.diff(bounds)))


class QualityChecker:
    def __init__(self, qcfg: dict, window_len: int):
        self.cfg = qcfg
        self.L = window_len
        self.ref: dict[str, dict] = {}

    def fit(self, vib: np.ndarray, cur: np.ndarray) -> "QualityChecker":
        lo, hi = self.cfg["rms_quantiles"]
        for name, x in (("vib", vib), ("cur", cur)):
            rms = np.sqrt((x.astype(np.float64) ** 2).mean(axis=2))  # (n, C)
            std = x.astype(np.float64).std(axis=2)
            self.ref[name] = {"median_std": np.median(std, axis=0).tolist(),
                              "rms_lo": np.quantile(rms, lo, axis=0).tolist(),
                              "rms_hi": np.quantile(rms, hi, axis=0).tolist()}
        return self

    def check_modality(self, name: str, x: np.ndarray | None, available: bool) -> list[str]:
        if not available or x is None or np.size(x) == 0:
            return ["unavailable"]
        flags = []
        x = np.asarray(x)
        if x.shape[-1] != self.L:
            flags.append("bad_length")
        if not np.all(np.isfinite(x)):
            flags.append("nonfinite")
            return flags
        ref = self.ref[name]
        m = self.cfg["rms_margin"]
        for c in range(x.shape[0]):
            xc = x[c].astype(np.float64)
            sd = xc.std()
            if sd < self.cfg["flat_std_rel"] * ref["median_std"][c]:
                flags.append("flatline")
            elif _longest_const_run(xc) > self.cfg["max_const_run_frac"] * xc.size:
                flags.append("constant_run")
            rng_ = xc.max() - xc.min()
            if rng_ > 0:
                tol = 1e-9 * rng_
                frac = (np.sum(xc >= xc.max() - tol) + np.sum(xc <= xc.min() + tol)) / xc.size
                if frac > self.cfg["clip_frac"]:
                    flags.append("clipping")
            r = np.sqrt(np.mean(xc ** 2))
            if r < ref["rms_lo"][c] / m or r > ref["rms_hi"][c] * m:
                flags.append("rms_out_of_range")
        return sorted(set(flags))

    def check_batch(self, vib, cur, avail) -> tuple[np.ndarray, list[list[str]], list[list[str]]]:
        """Returns usable (n,2) bool and per-window flag lists for vib and cur."""
        n = len(avail)
        usable = np.zeros((n, 2), bool)
        fv, fc = [], []
        for i in range(n):
            a = self.check_modality("vib", vib[i], bool(avail[i, 0]))
            b = self.check_modality("cur", cur[i], bool(avail[i, 1]))
            fv.append(a)
            fc.append(b)
            usable[i] = (not a, not b)
        return usable, fv, fc

    def state(self) -> dict:
        return {"cfg": self.cfg, "L": self.L, "ref": self.ref}

    @classmethod
    def from_state(cls, s: dict) -> "QualityChecker":
        q = cls(s["cfg"], s["L"])
        q.ref = s["ref"]
        return q
