"""Regression tests for fixed task-class metrics, decision cost and variability reporting."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from motor_fault.evaluation.metrics import INSPECT, confusion, decision_cost_from_confusion, metrics
from motor_fault.policy.router import decision_cost
from motor_fault.reporting.report import summarize

COST = {"cost_inspection": 0.25, "cost_error": 1.0, "cost_missed_fault_extra": 1.0}


def test_fixed_class_macro_f1_counts_absent_classes():
    y, pred = np.array([0, 1]), np.array([0, 2])
    m = metrics(y, pred, 3)
    assert np.isclose(m["accepted_macro_f1"], 1 / 3)
    assert np.isclose(m["macro_f1"], 1 / 3)
    assert np.isclose(m["accepted_macro_f1"], f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0))
    assert np.isclose(m["accepted_macro_f1_supported_classes"], 1 / 2)   # old definition, renamed
    assert np.isclose(m["macro_f1_supported_classes"], 1 / 2)


def test_class_vanishing_after_abstention_is_penalized():
    # every inner-ring window is inspected; accepted windows are perfect for the other two classes
    y = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([0, 0, 1, 1, INSPECT, INSPECT])
    m = metrics(y, pred, 3)
    assert np.isclose(m["accepted_macro_f1"], 2 / 3)
    assert np.isclose(m["accepted_macro_f1_supported_classes"], 1.0)


def test_accepted_macro_f1_undefined_when_nothing_accepted():
    m = metrics(np.array([0, 1, 2]), np.full(3, INSPECT), 3)
    assert np.isnan(m["accepted_macro_f1"]) and np.isnan(m["accepted_accuracy"])
    assert m["macro_f1"] == 0.0 and m["coverage"] == 0.0


def test_accepted_macro_f1_equals_sklearn_on_accepted_subset(rng):
    y = rng.integers(0, 3, 500)
    pred = np.where(rng.random(500) < 0.3, INSPECT, rng.integers(0, 3, 500))
    acc = pred != INSPECT
    m = metrics(y, pred, 3)
    assert np.isclose(m["accepted_macro_f1"], f1_score(y[acc], pred[acc], labels=[0, 1, 2], average="macro", zero_division=0))
    # system macro-F1: inspected windows count as misses of their true class
    sys_pred = np.where(acc, pred, 3)
    assert np.isclose(m["macro_f1"], f1_score(y, sys_pred, labels=[0, 1, 2], average="macro", zero_division=0))


def test_decision_cost_matches_policy_objective(rng):
    y = np.array([0, 1, 1, 2, 2, 0])
    pred = np.array([0, 0, INSPECT, 2, 1, 1])
    # costs: 0, 1+1 (fault accepted as healthy), 0.25, 0, 1, 1 -> 4.25 / 6
    cm = confusion(y, pred, 3)
    assert np.isclose(decision_cost_from_confusion(cm, COST), 4.25 / 6)
    assert np.isclose(metrics(y, pred, 3, COST)["decision_cost"], 4.25 / 6)
    y2 = rng.integers(0, 3, 300)
    p2 = np.where(rng.random(300) < 0.2, INSPECT, rng.integers(0, 3, 300))
    assert np.isclose(decision_cost_from_confusion(confusion(y2, p2, 3), COST), decision_cost(y2, p2, 3, COST))


def test_between_fold_sd_averages_seeds_within_fold():
    """Two folds x two seeds. Unit macro-F1: fold0 = {1.0, 0.0 (all inspected)}, fold1 = {1.0, 1.0}."""
    rows = []
    for fold in (0, 1):
        for seed in (0, 1):
            for c in range(3):
                pred = INSPECT if (fold == 0 and seed == 1) else c
                rows.append({"bearing_id": f"B{fold}{c}", "condition_id": "x", "true": c, "pred": pred, "count": 5,
                             "model": "m", "scenario": "clean", "kind": "clean", "target": "none", "severity": np.nan,
                             "protocol": "A", "fold": fold, "seed": seed})
    counts = pd.DataFrame(rows)
    bl = {f"B{f}{c}": c for f in (0, 1) for c in range(3)}
    P = summarize(counts, 3, bl, COST)["pooled"].iloc[0]
    units = np.array([1.0, 0.0, 1.0, 1.0])
    assert np.isclose(P["fold_seed_unit_macro_f1_sd"], units.std())        # old "fold SD", renamed
    assert np.isclose(P["between_fold_macro_f1_sd"], np.std([0.5, 1.0], ddof=1))
    assert np.isclose(P["fold_mean_macro_f1"], 0.75)
    assert P["n_folds"] == 2
