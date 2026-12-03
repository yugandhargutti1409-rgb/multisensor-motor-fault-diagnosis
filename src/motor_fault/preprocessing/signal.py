"""Deterministic signal preprocessing: anti-aliased decimation and windowing.

Vibration and current are sampled on one shared 64 kHz time axis (verified per file), so
both modalities are decimated with the *same* linear-phase polyphase FIR filter
(scipy.signal.resample_poly, Kaiser window) and stay sample-aligned. resample_poly
compensates the filter delay; zero-padding transients at recording edges are trimmed.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly

EDGE_TRIM_S = 0.01


def decimation_factor(fs_in: float, fs_out: float) -> int:
    q = fs_in / fs_out
    if abs(q - round(q)) > 1e-9 or round(q) < 1:
        raise ValueError(f"target_fs {fs_out} must divide input rate {fs_in} by an integer")
    return int(round(q))


def decimate(x: np.ndarray, q: int) -> np.ndarray:
    """Anti-aliased decimation along the last axis. q == 1 returns a copy."""
    if not np.all(np.isfinite(x)):
        raise ValueError("decimate(): input contains non-finite samples; raw data must be audited first")
    if q == 1:
        return np.array(x, dtype=np.float64, copy=True)
    return resample_poly(x, up=1, down=q, axis=-1)


def n_windows(n_samples: int, win: int, hop: int) -> int:
    if n_samples < win:
        return 0
    return (n_samples - win) // hop + 1


def window_params(fs: float, window_s: float, overlap: float) -> tuple[int, int]:
    win = int(round(window_s * fs))
    hop = max(1, int(round(win * (1.0 - overlap))))
    if win < 16:
        raise ValueError(f"window of {win} samples is too short")
    return win, hop


def window_starts(n_samples: int, win: int, hop: int) -> np.ndarray:
    """Start indices of windows fully contained in one recording (never crossing its boundary)."""
    k = n_windows(n_samples, win, hop)
    return np.arange(k, dtype=np.int64) * hop
