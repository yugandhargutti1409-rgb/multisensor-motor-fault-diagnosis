"""Compact, documented per-channel signal features (vectorized over windows).

For each channel of a window x[0..L-1] (raw physical units after decimation):
  rms          sqrt(mean(x^2))
  std          population standard deviation
  p2p          max(x) - min(x)
  crest        max|x| / rms                  (0 if rms == 0)
  skew         E[(x-mu)^3] / sigma^3         (0 if sigma == 0)
  kurt         E[(x-mu)^4] / sigma^4         (Pearson, Gaussian = 3; 0 if sigma == 0)
  spec_entropy -sum(p log p) / log(K) over the one-sided power spectrum of the mean-removed,
               Hann-windowed signal, excluding DC; in [0, 1]; 0 if total power == 0
  dom_freq     frequency (Hz) of the largest non-DC spectral bin; 0 if total power == 0
  band_k       fraction of non-DC spectral power in [edge_k, edge_k+1) Hz; 0 if power == 0
Non-finite input raises: features are only computed on audited/quality-passed data.
"""
from __future__ import annotations

import numpy as np

BASE_FEATURES = ["rms", "std", "p2p", "crest", "skew", "kurt", "spec_entropy", "dom_freq"]


def feature_names(prefix: str, band_edges: list[float]) -> list[str]:
    bands = [f"band_{int(band_edges[i])}_{int(band_edges[i + 1])}" for i in range(len(band_edges) - 1)]
    return [f"{prefix}_{n}" for n in BASE_FEATURES + bands]


def channel_features(x: np.ndarray, fs: float, band_edges: list[float]) -> np.ndarray:
    """x: (n, L) -> (n, 8 + n_bands) float64."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("expected (n_windows, L)")
    if x.shape[1] < 4:
        raise ValueError(f"window too short for features: {x.shape[1]} samples")
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite samples passed to feature extraction")
    n, L = x.shape
    mu = x.mean(1)
    xc = x - mu[:, None]
    var = (xc ** 2).mean(1)
    sd = np.sqrt(var)
    rms = np.sqrt((x ** 2).mean(1))
    peak = np.abs(x).max(1)
    p2p = x.max(1) - x.min(1)
    tiny = sd <= 1e-12 * np.maximum(1.0, np.abs(mu))
    safe_sd = np.where(tiny, 1.0, sd)
    skew = np.where(tiny, 0.0, (xc ** 3).mean(1) / safe_sd ** 3)
    kurt = np.where(tiny, 0.0, (xc ** 4).mean(1) / safe_sd ** 4)
    crest = np.where(rms > 0, peak / np.where(rms > 0, rms, 1.0), 0.0)

    win = np.hanning(L)
    spec = np.abs(np.fft.rfft(xc * win[None, :], axis=1)) ** 2
    freqs = np.fft.rfftfreq(L, d=1.0 / fs)
    spec = spec[:, 1:]
    freqs = freqs[1:]
    tot = spec.sum(1)
    has_power = tot > 1e-30
    p = spec / np.where(has_power, tot, 1.0)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(p > 0, p * np.log(p), 0.0).sum(1) / np.log(spec.shape[1])
    ent = np.where(has_power, ent, 0.0)
    dom = np.where(has_power, freqs[np.argmax(spec, axis=1)], 0.0)
    bands = []
    for bi, (lo, hi) in enumerate(zip(band_edges[:-1], band_edges[1:])):
        last = bi == len(band_edges) - 2
        m = (freqs >= lo) & ((freqs <= hi) if last else (freqs < hi))  # last band includes Nyquist
        bands.append(np.where(has_power, spec[:, m].sum(1) / np.where(has_power, tot, 1.0), 0.0))
    out = np.column_stack([rms, sd, p2p, crest, skew, kurt, ent, dom] + bands)
    assert np.all(np.isfinite(out))
    return out


def modality_features(x: np.ndarray, fs: float, band_edges: list[float], prefix: str) -> tuple[np.ndarray, list[str]]:
    """x: (n, C, L) -> concatenated per-channel features and names."""
    feats, names = [], []
    for c in range(x.shape[1]):
        feats.append(channel_features(x[:, c], fs, band_edges))
        names += feature_names(f"{prefix}{c + 1}", band_edges)
    return np.concatenate(feats, axis=1), names
