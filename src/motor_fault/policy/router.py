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
from sklearn.metrics import f1_score

from ..calibration.temperature import calibrated_probs, fit_temperature

INSPECT = -1
CANDIDATES = {"both": ["fusion_std", "fusion_masked"],
              "vib_only": ["cnn_vib", "fusion_masked"],
              "cur_only": ["cnn_cur", "fusion_masked"]}
EXPERT_FOR = {"vib_only": "cnn_vib", "cur_only": "cnn_cur"}
STATE_AVAIL = {"both": (1, 1), "vib_only": (1, 0), "cur_only": (0, 1)}
POLICY_VERSION = "policy-v1"


@dataclass
class PolicyConfig:
    routes: dict
    temperatures: dict              # key "<model>@<state>"
    thresholds: dict                # per state
    conflict_enabled: bool = False
    conflict_conf: float = 0.9
    selection_log: dict = field(default_factory=dict)
    version: str = POLICY_VERSION

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=float)

    @classmethod
    def from_dict(cls, d: dict) -> "PolicyConfig":
        return cls(**d)


def state_of(usable: np.ndarray) -> np.ndarray:
    """usable (n,2) bool -> array of state names ('both','vib_only','cur_only','none')."""
    s = np.full(len(usable), "none", dtype=object)
    s[usable[:, 0] & usable[:, 1]] = "both"
    s[usable[:, 0] & ~usable[:, 1]] = "vib_only"
    s[~usable[:, 0] & usable[:, 1]] = "cur_only"
    return s


def decide(pc: PolicyConfig, usable: np.ndarray, logits_fn, use_abstention: bool = True) -> dict:
    """logits_fn(model_name, state, idx) -> logits (len(idx), K) for windows idx with that state's
    availability mask. Returns arrays: pred (INSPECT for inspection), conf, route, reason, probs."""
    n = len(usable)
    st = state_of(usable)
    pred = np.full(n, INSPECT, dtype=int)
    conf = np.full(n, np.nan)
    route = np.full(n, "none", dtype=object)
    reason = np.full(n, "no_usable_sensor", dtype=object)
    probs = None
    for s in ("both", "vib_only", "cur_only"):
        idx = np.flatnonzero(st == s)
        if len(idx) == 0:
            continue
        m = pc.routes[s]
        p = calibrated_probs(logits_fn(m, s, idx), pc.temperatures[f"{m}@{s}"])
        if probs is None:
            probs = np.full((n, p.shape[1]), np.nan)
        probs[idx] = p
        c = p.max(1)
        yhat = p.argmax(1)
        conf[idx] = c
        route[idx] = m
        ok = np.ones(len(idx), bool)
        rsn = np.full(len(idx), "accepted", dtype=object)
        if use_abstention:
            low = c < pc.thresholds[s]
            rsn[low] = "low_confidence"
            ok &= ~low
            if s == "both" and pc.conflict_enabled:
                pv = calibrated_probs(logits_fn("cnn_vib", "vib_only", idx), pc.temperatures["cnn_vib@vib_only"])
                pcur = calibrated_probs(logits_fn("cnn_cur", "cur_only", idx), pc.temperatures["cnn_cur@cur_only"])
                conflict = ((pv.argmax(1) != pcur.argmax(1)) & (pv.max(1) >= pc.conflict_conf)
                            & (pcur.max(1) >= pc.conflict_conf) & ok)
                rsn[conflict] = "conflicting_experts"
                ok &= ~conflict
        pred[idx[ok]] = yhat[ok]
        reason[idx] = rsn
    return {"pred": pred, "conf": conf, "route": route, "reason": reason, "state": st, "probs": probs}


def decision_cost(y, pred, n_classes, pcfg) -> float:
    """Validation objective. Per window: inspection = cost_inspection; wrong accepted prediction =
    cost_error (+ cost_missed_fault_extra if a true fault is accepted as healthy, class 0)."""
    insp = pred == INSPECT
    wrong = (~insp) & (pred != y)
    missed = (~insp) & (y != 0) & (pred == 0)
    c = (pcfg["cost_inspection"] * insp.sum() + pcfg["cost_error"] * wrong.sum()
         + pcfg["cost_missed_fault_extra"] * missed.sum())
    return float(c / max(len(y), 1))


def select_threshold(probs: np.ndarray, y: np.ndarray, pcfg: dict, n_classes: int) -> tuple[float, list]:
    log = []
    best = (np.inf, 0.0)
    for t in pcfg["threshold_grid"]:
        pred = np.where(probs.max(1) >= t, probs.argmax(1), INSPECT)
        cov = float((pred != INSPECT).mean())
        cost = decision_cost(y, pred, n_classes, pcfg)
        feasible = cov >= pcfg["min_coverage"]
        log.append({"threshold": t, "coverage": cov, "cost": cost, "feasible": feasible})
        if feasible and cost < best[0] - 1e-12:
            best = (cost, t)
    return float(best[1]), log


def calibrate_policy(val_logits_fn, y_val: np.ndarray, n_classes: int, pcfg: dict, available_models) -> PolicyConfig:
    """val_logits_fn(model, state) -> clean validation logits under that state's availability."""
    routes, temps, thr, log = {}, {}, {}, {"route_scores": {}, "thresholds": {}}
    for s, cands in CANDIDATES.items():
        scores = {}
        for m in cands:
            if m not in available_models:
                continue
            lg = val_logits_fn(m, s)
            scores[m] = float(f1_score(y_val, lg.argmax(1), average="macro", labels=list(range(n_classes)), zero_division=0))
        # deterministic tie-break: first candidate in CANDIDATES order
        routes[s] = max(scores, key=lambda k: (scores[k], -cands.index(k)))
        log["route_scores"][s] = scores
        for m in set([routes[s], EXPERT_FOR.get(s, routes[s])]) & set(available_models):
            temps[f"{m}@{s}"] = fit_temperature(val_logits_fn(m, s), y_val)
        p = calibrated_probs(val_logits_fn(routes[s], s), temps[f"{routes[s]}@{s}"])
        thr[s], log["thresholds"][s] = select_threshold(p, y_val, pcfg, n_classes)
    pc = PolicyConfig(routes=routes, temperatures=temps, thresholds=thr, conflict_conf=pcfg["conflict_conf"],
                      selection_log=log)
    # conflict rule: enable only if it lowers the validation cost
    usable = np.ones((len(y_val), 2), bool)
    fn = lambda m, s, idx: val_logits_fn(m, s)[idx]  # noqa: E731
    costs = {}
    for flag in (False, True):
        pc.conflict_enabled = flag
        costs[flag] = decision_cost(y_val, decide(pc, usable, fn)["pred"], n_classes, pcfg)
    pc.conflict_enabled = costs[True] < costs[False] - 1e-12
    log["conflict_rule_val_cost"] = {str(k): v for k, v in costs.items()}
    return pc
