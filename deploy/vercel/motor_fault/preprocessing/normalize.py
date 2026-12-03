"""Learned preprocessing (fit on TRAINING windows only)."""
from __future__ import annotations

import numpy as np


class ChannelStandardizer:
    """Per-channel mean/std over all time samples of the training windows.

    After transform, a masked/unavailable modality is represented by exact zeros, which equals
    the training mean in normalized units, plus an explicit availability indicator.
    """

    def __init__(self):
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.n_fit: int = 0

    def fit(self, x: np.ndarray) -> "ChannelStandardizer":
        if x.ndim != 3:
            raise ValueError("expected (n, channels, time)")
        if not np.all(np.isfinite(x)):
            raise ValueError("training data contain non-finite values")
        x64 = x.astype(np.float64)
        self.mean = x64.mean(axis=(0, 2))
        self.std = x64.std(axis=(0, 2))
        self.std = np.where(self.std < 1e-12, 1.0, self.std)
        self.n_fit = x.shape[0]
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None:
            raise RuntimeError("standardizer not fitted")
        return ((x - self.mean[None, :, None]) / self.std[None, :, None]).astype(np.float32)

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "n_fit": self.n_fit}

    @classmethod
    def from_state(cls, s: dict) -> "ChannelStandardizer":
        o = cls()
        o.mean, o.std, o.n_fit = np.asarray(s["mean"]), np.asarray(s["std"]), s["n_fit"]
        return o
