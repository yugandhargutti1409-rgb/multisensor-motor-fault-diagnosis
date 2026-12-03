"""Metrics with explicit handling of inspection requests (pred == -1).

Definitions (y = true class, class 0 = healthy; INSPECT = -1; K = number of TASK classes, fixed by
the configured class set, never inferred from which classes happen to occur in a subset):
  coverage                 = #accepted / #windows
  inspection_rate          = #inspect / #windows
  system macro-F1          = (1/K) * sum over ALL K task classes of F1_c, with
                               precision_c = #(pred=c & y=c) / #(pred=c)           [accepted only]
                               recall_c    = #(pred=c & y=c) / #(y=c)              [ALL windows of c;
                                             an inspected window is NOT a correct diagnosis]
  accepted macro-F1        = (1/K) * sum over ALL K task classes of F1_c computed on accepted
                             windows only (recall denominator = accepted windows of class c).
                             A class that disappears after abstention contributes F1 = 0.
                             Undefined (NaN) when no window is accepted. Always reported with coverage.
  zero division            : a precision/recall/F1 with an empty denominator is 0 (identical to
                             sklearn f1_score(labels=range(K), average="macro", zero_division=0)).
  *_supported_classes      : the previous definitions, kept under unambiguous names for comparison:
                             mean of F1_c over classes with >= 1 true window (system) or >= 1
                             ACCEPTED true window (accepted). They can hide a class that vanishes.
  aggregate fault recall   = #(y!=0 & pred in faults) / #(y!=0)                     [inspect = not recalled]
  fault_inspected_rate     = #(y!=0 & pred=INSPECT) / #(y!=0)
  fault_missed_rate        = #(y!=0 & pred=0) / #(y!=0)       (faults accepted as healthy)
  healthy_false_alarm_rate = #(y=0 & pred in faults) / #(y=0) [denominator: ALL healthy windows]
  healthy_inspected_rate   = #(y=0 & pred=INSPECT) / #(y=0)
  accuracy (system)        = #(pred=y) / #windows             [inspect counts as not correct]
  decision_cost            = mean per-window cost with the FROZEN policy weights (config `policy`):
                             cost_inspection per inspection, cost_error per wrong accepted prediction,
                             + cost_missed_fault_extra if that wrong prediction is "healthy" for a true
                             fault. Same function the policy was calibrated with on validation data.
                             The weights are assumptions, not empirically established costs.
Per-bearing results use the correct-diagnosis rate (a bearing has one true class, so a full-task
macro-F1 is not meaningful there).
"""
from __future__ import annotations

import numpy as np

INSPECT = -1


def confusion(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    """(n_classes, n_classes + 1) counts; last column = inspection."""
    cm = np.zeros((n_classes, n_classes + 1), dtype=np.int64)
    p = np.where(pred == INSPECT, n_classes, pred)
    np.add.at(cm, (y, p), 1)
    return cm


def metrics_from_confusion(cm: np.ndarray) -> dict:
    K = cm.shape[0]
    n = cm.sum()
    tp = np.diag(cm[:, :K]).astype(float)
    pred_c = cm[:, :K].sum(0).astype(float)
    true_c = cm.sum(1).astype(float)
    prec = np.divide(tp, pred_c, out=np.zeros(K), where=pred_c > 0)
    rec = np.divide(tp, true_c, out=np.zeros(K), where=true_c > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    present = true_c > 0
    acc_cm = cm[:, :K]
    acc_true = acc_cm.sum(1).astype(float)
    a_rec = np.divide(tp, acc_true, out=np.zeros(K), where=acc_true > 0)
    a_f1 = np.divide(2 * prec * a_rec, prec + a_rec, out=np.zeros(K), where=(prec + a_rec) > 0)
    insp = cm[:, K].sum()
    n_acc = n - insp
    out = {
        "n": int(n),
        "coverage": float(n_acc / n) if n else np.nan,
        "inspection_rate": float(insp / n) if n else np.nan,
        "accuracy": float(tp.sum() / n) if n else np.nan,
        "macro_f1": float(f1.mean()) if n else np.nan,
        "macro_f1_supported_classes": float(f1[present].mean()) if present.any() else np.nan,
        "accepted_macro_f1": float(a_f1.mean()) if n_acc > 0 else np.nan,
        "accepted_macro_f1_supported_classes": float(a_f1[acc_true > 0].mean()) if (acc_true > 0).any() else np.nan,
        "accepted_accuracy": float(tp.sum() / n_acc) if n_acc > 0 else np.nan,
    }
    for c in range(K):
        out[f"precision_{c}"] = float(prec[c])
        out[f"recall_{c}"] = float(rec[c]) if true_c[c] > 0 else np.nan
        out[f"f1_{c}"] = float(f1[c]) if true_c[c] > 0 else np.nan
    nf = cm[1:].sum()
    nh = cm[0].sum()
    out["n_fault"], out["n_healthy"] = int(nf), int(nh)
    out["fault_recall"] = float(cm[1:, 1:K].sum() / nf) if nf else np.nan
    out["fault_inspected_rate"] = float(cm[1:, K].sum() / nf) if nf else np.nan
    out["fault_missed_rate"] = float(cm[1:, 0].sum() / nf) if nf else np.nan
    out["healthy_false_alarm_rate"] = float(cm[0, 1:K].sum() / nh) if nh else np.nan
    out["healthy_inspected_rate"] = float(cm[0, K].sum() / nh) if nh else np.nan
    out["n_correct"] = int(tp.sum())
    out["n_wrong"] = int(n - insp - tp.sum())
    out["n_inspect"] = int(insp)
    return out


def decision_cost_from_confusion(cm: np.ndarray, pcfg: dict) -> float:
    """Mean per-window decision cost (see module docstring); NaN for an empty confusion matrix."""
    K = cm.shape[0]
    n = cm.sum()
    if not n:
        return np.nan
    wrong = cm[:, :K].sum() - np.trace(cm[:, :K])
    missed = cm[1:, 0].sum()
    c = pcfg["cost_inspection"] * cm[:, K].sum() + pcfg["cost_error"] * wrong + pcfg["cost_missed_fault_extra"] * missed
    return float(c / n)


def metrics(y, pred, n_classes, cost_cfg: dict | None = None) -> dict:
    cm = confusion(np.asarray(y), np.asarray(pred), n_classes)
    out = metrics_from_confusion(cm)
    if cost_cfg is not None:
        out["decision_cost"] = decision_cost_from_confusion(cm, cost_cfg)
    return out


def bearing_accuracy(cm_by_bearing: dict[str, np.ndarray]) -> dict[str, float]:
    """Per-bearing correct-diagnosis rate (each bearing has one true class)."""
    out = {}
    for b, cm in cm_by_bearing.items():
        K = cm.shape[0]
        out[b] = float(np.trace(cm[:, :K]) / cm.sum()) if cm.sum() else np.nan
    return out


def bearing_balanced_recall(per_bearing_acc: dict[str, float], bearing_label: dict[str, int]) -> float:
    """Mean over classes of (mean over that class's bearings of per-bearing accuracy):
    every bearing within a class weighs equally, every class weighs equally."""
    by = {}
    for b, a in per_bearing_acc.items():
        by.setdefault(bearing_label[b], []).append(a)
    return float(np.mean([np.mean(v) for v in by.values()]))


def cluster_bootstrap_ci(per_bearing_acc: dict, bearing_label: dict, n_boot=2000, seed=0, alpha=0.05):
    """Bearing-level (cluster) bootstrap of the bearing-balanced recall: resample bearings with
    replacement *within each class*. Windows are never resampled as independent units."""
    rng = np.random.default_rng(seed)
    by = {}
    for b, a in per_bearing_acc.items():
        by.setdefault(bearing_label[b], []).append(a)
    arrs = [np.asarray(v) for v in by.values()]
    stats = [np.mean([rng.choice(a, size=len(a), replace=True).mean() for a in arrs]) for _ in range(n_boot)]
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))
