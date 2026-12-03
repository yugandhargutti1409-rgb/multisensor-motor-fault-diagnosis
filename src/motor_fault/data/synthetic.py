"""Deterministic SYNTHETIC fixture written in the Paderborn on-disk layout.

Purpose: integration/smoke tests of the full pipeline only. The signals are crude
stand-ins (impulse trains + sinusoids + noise). Results on this fixture say NOTHING
about real motor-fault diagnosis.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io as sio

from .paderborn import CONDITIONS

_FACT_HEALTHY = "Profile of rolling bearing damage (Bearing: {code})\nSYNTHETIC FIXTURE - no damage section\n"
_FACT_DAMAGED = ("Profile of rolling bearing damage (Bearing: {code})\nSYNTHETIC FIXTURE\n"
                 "Number of damages 1\nMode   artificial\nComponent  {comp}\n"
                 "Extent of damage 1\nDamage occurrence Damage method synthetic\n")


def _paderborn_struct(vib, cur1, cur2, fs):
    n = vib.size
    t = np.arange(n) / fs
    xdt = np.dtype([("Name", "O"), ("Type", "O"), ("Data", "O"), ("Unit", "O"), ("Raster", "O")])
    X = np.zeros((1, 3), dtype=xdt)
    for i, (r, d) in enumerate([("Mech_4kHz", t[::16]), ("HostService", t), ("Temp_1Hz", t[:: int(fs)])]):
        X[0, i] = (np.array([]), 4, d[None, :], np.array([]), np.array([r]))
    ydt = np.dtype([("Name", "O"), ("Type", "O"), ("Data", "O"), ("Unit", "O"), ("Raster", "O"),
                    ("Device", "O"), ("XIndex", "O"), ("DownSampling", "O")])
    names = [("force", 1, np.full(t[::16].size, 1000.0)), ("phase_current_1", 2, cur1),
             ("phase_current_2", 2, cur2), ("speed", 1, np.full(t[::16].size, 1500.0)),
             ("temp_2_bearing_module", 3, np.full(t[:: int(fs)].size, 45.0)),
             ("torque", 1, np.full(t[::16].size, 0.7)), ("vibration_1", 2, vib)]
    Y = np.zeros((1, len(names)), dtype=ydt)
    for i, (nm, xi, d) in enumerate(names):
        Y[0, i] = (np.array([nm]), 4, np.asarray(d)[None, :], np.array([]), np.array(["x"]),
                   np.array(["Platform"]), np.array([[xi]]), np.array([[1]]))
    sdt = np.dtype([("X", "O"), ("Y", "O")])
    s = np.zeros((1, 1), dtype=sdt)
    s[0, 0] = (X, Y)
    return s


def synth_signals(cls: int, bearing_seed: int, rec_seed: int, n: int, fs: float, speed_rpm: float):
    rng = np.random.default_rng([bearing_seed, rec_seed])
    t = np.arange(n) / fs
    fr = speed_rpm / 60.0
    vib = 0.3 * rng.standard_normal(n) + 0.05 * np.sin(2 * np.pi * fr * t)
    gain = 1.0 + 0.2 * rng.standard_normal()   # bearing-to-bearing variability
    if cls in (1, 2):
        f_fault = fr * (3.05 if cls == 1 else 4.95)
        period = int(fs / f_fault)
        imp = np.zeros(n)
        imp[rng.integers(0, period)::period] = 1.0
        ring = np.exp(-np.arange(200) / 25.0) * np.sin(2 * np.pi * 3000 * np.arange(200) / fs)
        burst = np.convolve(imp, ring)[:n]
        if cls == 2:
            burst *= 1 + 0.6 * np.sin(2 * np.pi * fr * t)
        vib = vib + 1.2 * gain * burst
    fe = 4 * fr
    side = {0: 0.0, 1: 0.02, 2: 0.03}[cls] * gain
    ph = rng.uniform(0, 2 * np.pi)
    cur1 = 1.8 * np.sin(2 * np.pi * fe * t + ph) + side * np.sin(2 * np.pi * (fe + 3 * fr) * t) + 0.02 * rng.standard_normal(n)
    cur2 = 1.8 * np.sin(2 * np.pi * fe * t + ph - 2 * np.pi / 3) + side * np.sin(2 * np.pi * (fe - 3 * fr) * t) + 0.02 * rng.standard_normal(n)
    return vib, cur1, cur2


def write_synthetic_dataset(root: str | Path, n_bearings_per_class: int = 3, n_recordings: int = 4,
                            duration_s: float = 1.0, fs: float = 64000.0, conditions=None) -> Path:
    root = Path(root)
    conditions = conditions or list(CONDITIONS)
    n = int(duration_s * fs)
    prefix = {0: "S0", 1: "SA", 2: "SI"}
    comp = {1: "OR", 2: "IR"}
    for cls in (0, 1, 2):
        for b in range(n_bearings_per_class):
            code = f"{prefix[cls]}{b + 1:02d}"
            bdir = root / code
            bdir.mkdir(parents=True, exist_ok=True)
            txt = _FACT_HEALTHY.format(code=code) if cls == 0 else _FACT_DAMAGED.format(code=code, comp=comp[cls])
            (bdir / f"{code}.txt").write_text(txt, encoding="utf-8")
            bseed = 1000 * cls + b
            for cond in conditions:
                for r in range(1, n_recordings + 1):
                    stem = f"{cond}_{code}_{r}"
                    f = bdir / f"{stem}.mat"
                    if f.exists():
                        continue
                    rseed = r + 100 * list(CONDITIONS).index(cond)
                    vib, c1, c2 = synth_signals(cls, bseed, rseed, n, fs, CONDITIONS[cond]["speed_rpm"])
                    sio.savemat(str(f), {stem: _paderborn_struct(vib, c1, c2, fs)})
    return root
