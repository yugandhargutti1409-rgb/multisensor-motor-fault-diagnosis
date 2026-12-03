"""Deterministic, inspectable routing and inspection policy.

Decision for one window (sensor usability comes from known availability AND quality flags):
  both usable      -> route["both"]       (validated fusion route)
  only vibration   -> route["vib_only"]   (validated vibration fallback)
  only current     -> route["cur_only"]   (validated current fallback)
  neither usable   -> inspection_required ("no_usable_sensor")
Then, on the selected route:
  calibrated confidence = max softmax(logits / T_route)
  conf < threshold[state]                      -> inspection_required ("low_confidence")
  [both state, if conflict rule enabled] the unimodal experts disagree while each has
  calibrated confidence >= conflict_conf       -> inspection_required ("conflicting_experts")
  otherwise                                    -> prediction
Routes, temperatures, thresholds and the conflict switch are selected on the validation split
(calibrate_policy) and frozen before any test evaluation.
"""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass, field
import numpy as np
from ..calibration.temperature import calibrated_probs, fit_temperature
INSPECT = -1
CANDIDATES = {'both': ['fusion_std', 'fusion_masked'], 'vib_only': ['cnn_vib', 'fusion_masked'], 'cur_only': ['cnn_cur', 'fusion_masked']}
EXPERT_FOR = {'vib_only': 'cnn_vib', 'cur_only': 'cnn_cur'}
STATE_AVAIL = {'both': (1, 1), 'vib_only': (1, 0), 'cur_only': (0, 1)}
POLICY_VERSION = 'policy-v1'

@dataclass
class PolicyConfig:
    routes: dict
    temperatures: dict
    thresholds: dict
    conflict_enabled: bool = False
    conflict_conf: float = 0.9
    selection_log: dict = field(default_factory=dict)
    version: str = POLICY_VERSION

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=float)

    @classmethod
    def from_dict(cls, d: dict) -> 'PolicyConfig':
        return cls(**d)

def state_of(usable: np.ndarray) -> np.ndarray:
    """usable (n,2) bool -> array of state names ('both','vib_only','cur_only','none')."""
    s = np.full(len(usable), 'none', dtype=object)
    s[usable[:, 0] & usable[:, 1]] = 'both'
    s[usable[:, 0] & ~usable[:, 1]] = 'vib_only'
    s[~usable[:, 0] & usable[:, 1]] = 'cur_only'
    return s

def decide(pc: PolicyConfig, usable: np.ndarray, logits_fn, use_abstention: bool=True) -> dict:
    """logits_fn(model_name, state, idx) -> logits (len(idx), K) for windows idx with that state's
    availability mask. Returns arrays: pred (INSPECT for inspection), conf, route, reason, probs."""
    n = len(usable)
    st = state_of(usable)
    pred = np.full(n, INSPECT, dtype=int)
    conf = np.full(n, np.nan)
    route = np.full(n, 'none', dtype=object)
    reason = np.full(n, 'no_usable_sensor', dtype=object)
    probs = None
    for s in ('both', 'vib_only', 'cur_only'):
        idx = np.flatnonzero(st == s)
        if len(idx) == 0:
            continue
        m = pc.routes[s]
        p = calibrated_probs(logits_fn(m, s, idx), pc.temperatures[f'{m}@{s}'])
        if probs is None:
            probs = np.full((n, p.shape[1]), np.nan)
        probs[idx] = p
        c = p.max(1)
        yhat = p.argmax(1)
        conf[idx] = c
        route[idx] = m
        ok = np.ones(len(idx), bool)
        rsn = np.full(len(idx), 'accepted', dtype=object)
        if use_abstention:
            low = c < pc.thresholds[s]
            rsn[low] = 'low_confidence'
            ok &= ~low
            if s == 'both' and pc.conflict_enabled:
                pv = calibrated_probs(logits_fn('cnn_vib', 'vib_only', idx), pc.temperatures['cnn_vib@vib_only'])
                pcur = calibrated_probs(logits_fn('cnn_cur', 'cur_only', idx), pc.temperatures['cnn_cur@cur_only'])
                conflict = (pv.argmax(1) != pcur.argmax(1)) & (pv.max(1) >= pc.conflict_conf) & (pcur.max(1) >= pc.conflict_conf) & ok
                rsn[conflict] = 'conflicting_experts'
                ok &= ~conflict
        pred[idx[ok]] = yhat[ok]
        reason[idx] = rsn
    return {'pred': pred, 'conf': conf, 'route': route, 'reason': reason, 'state': st, 'probs': probs}