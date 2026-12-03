"""Seeded engine for SIMULATED sensor disturbances, applied to held-out test windows.

All disturbances are applied in physical units to decimated windows (before normalization).
Labels are never changed. Each realization is seeded by (global seed, scenario, window row),
so every model sees bit-identical disturbed inputs.

Definitions (per channel c of a window):
  noise   : x + n, n ~ N(0, s^2) rescaled so that the realized noise power equals
            P_ref / 10^(SNR_dB/10), with P_ref = var(x_c) (mean-removed signal power of the
            clean window, i.e. AC power). SNR is therefore exact per channel and window.
            Zero-power channels (var == 0): SNR undefined -> no noise added, flagged in the
            returned info ("snr_undefined").
  flatline: x_c := x_c[0] (sensor frozen at its first value for the whole window).
  dropout : contiguous segment of length round(frac * L) at a random position set to 0
            (simulated transmission drop-out, value reported as 0).
  clip    : x_c := clip(x_c, -a, a) with a = level * max|x_c| (symmetric saturation).
  missing : modality not delivered (availability flag = 0, values set to NaN so any
            accidental use is detectable). This is KNOWN unavailability.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Scenario:
    name: str
    kind: str          # clean | missing | noise | flatline | dropout | clip
    target: str        # none | vib | cur | both
    severity: float | None = None

    @property
    def severity_label(self) -> str:
        return "" if self.severity is None else f"{self.severity:g}"


def build_scenarios(dcfg: dict) -> list[Scenario]:
    sc = [Scenario("clean", "clean", "none"),
          Scenario("vib_missing", "missing", "vib"), Scenario("cur_missing", "missing", "cur"),
          Scenario("both_missing", "missing", "both")]
    for t in ("vib", "cur", "both"):
        for s in dcfg["snr_db"]:
            sc.append(Scenario(f"noise_{t}_snr{s:g}", "noise", t, float(s)))
    for t in ("vib", "cur", "both"):
        sc.append(Scenario(f"flatline_{t}", "flatline", t))
    for t in ("vib", "cur", "both"):
        sc.append(Scenario(f"dropout_{t}", "dropout", t, float(dcfg["dropout_frac"])))
    for t in ("vib", "cur"):
        for lv in dcfg["clip_levels"]:
            sc.append(Scenario(f"clip_{t}_{lv:g}", "clip", t, float(lv)))
    return sc


def _rng(seed: int, scenario: str, row: int, mod: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(scenario.encode()), int(row), zlib.crc32(mod.encode())])


def add_noise_snr(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """x: (C, L). Returns disturbed copy and per-channel achieved SNR (nan if undefined)."""
    y = x.astype(np.float64).copy()
    achieved = np.full(x.shape[0], np.nan)
    for c in range(x.shape[0]):
        p_ref = float(np.var(y[c]))
        if p_ref <= 0.0:
            continue
        n = rng.standard_normal(x.shape[1])
        n -= n.mean()
        n *= np.sqrt(p_ref / 10 ** (snr_db / 10) / np.mean(n ** 2))
        achieved[c] = 10 * np.log10(p_ref / np.mean(n ** 2))
        y[c] += n
    return y.astype(x.dtype), achieved


def disturb_modality(x: np.ndarray, sc: Scenario, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    info: dict = {}
    if sc.kind == "noise":
        y, ach = add_noise_snr(x, sc.severity, rng)
        info["achieved_snr_db"] = ach.tolist()
        info["snr_undefined"] = bool(np.isnan(ach).any())
        return y, info
    if sc.kind == "flatline":
        return np.repeat(x[:, :1], x.shape[1], axis=1), info
    if sc.kind == "dropout":
        L = x.shape[1]
        k = int(round(sc.severity * L))
        s = int(rng.integers(0, L - k + 1))
        y = x.copy()
        y[:, s:s + k] = 0.0
        info["dropout_start"] = s
        return y, info
    if sc.kind == "clip":
        y = x.copy()
        for c in range(x.shape[0]):
            a = sc.severity * float(np.max(np.abs(x[c])))
            y[c] = np.clip(x[c], -a, a)
        return y, info
    raise ValueError(sc.kind)


def apply_scenario(vib: np.ndarray, cur: np.ndarray, rows: np.ndarray, sc: Scenario, seed: int):
    """vib (n,1,L), cur (n,2,L) physical units; rows = window-table ids used for seeding.
    Returns (vib', cur', avail (n,2) float32 of KNOWN availability, info list)."""
    n = len(vib)
    avail = np.ones((n, 2), np.float32)
    vib2, cur2 = vib.copy(), cur.copy()
    infos: list[dict] = [{} for _ in range(n)]
    if sc.kind == "clean":
        return vib2, cur2, avail, infos
    targets = ["vib", "cur"] if sc.target == "both" else [sc.target]
    if sc.kind == "missing":
        if "vib" in targets:
            vib2[:] = np.nan
            avail[:, 0] = 0
        if "cur" in targets:
            cur2[:] = np.nan
            avail[:, 1] = 0
        return vib2, cur2, avail, infos
    for i in range(n):
        for t in targets:
            arr = vib2 if t == "vib" else cur2
            arr[i], inf = disturb_modality(arr[i], sc, _rng(seed, sc.name, rows[i], t))
            infos[i].update({f"{t}_{k}": v for k, v in inf.items()})
    return vib2, cur2, avail, infos
