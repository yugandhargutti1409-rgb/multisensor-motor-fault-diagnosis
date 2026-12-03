"""Temperature scaling fitted on VALIDATION logits only.

A single scalar T per route is fitted by minimizing validation NLL (bounded search over
log T in [log 0.05, log 20]). One parameter limits overfitting to the small number of
validation bearings, but validation windows are correlated (few bearings), so the calibrated
probabilities are at best approximately calibrated for bearings like the validation ones.
They are used as a ranking/abstention score, not as proof of trustworthy uncertainty.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax


def nll(logits: np.ndarray, y: np.ndarray, T: float) -> float:
    lp = log_softmax(logits / T, axis=1)
    return float(-lp[np.arange(len(y)), y].mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    if len(y) == 0:
        return 1.0
    r = minimize_scalar(lambda lt: nll(logits, y, float(np.exp(lt))), bounds=(np.log(0.05), np.log(20.0)),
                        method="bounded")
    return float(np.exp(r.x))


def calibrated_probs(logits: np.ndarray, T: float) -> np.ndarray:
    return softmax(logits / T, axis=1)


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(1)
    pred = probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)
