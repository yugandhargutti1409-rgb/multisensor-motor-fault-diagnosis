import numpy as np
import pytest

from motor_fault.config import load_config
from motor_fault.evaluation.metrics import INSPECT, cluster_bootstrap_ci, metrics
from motor_fault.policy.quality import QualityChecker
from motor_fault.policy.router import PolicyConfig, calibrate_policy, decide

PC = load_config(None)["policy"]


def _logit_table(n, K=3):
    # model-specific constant logits so the route used is identifiable from the prediction
    base = {"fusion_masked": 0, "fusion_std": 1, "cnn_vib": 2, "cnn_cur": 0}
    out = {}
    for m, cls in base.items():
        lg = np.zeros((n, K))
        lg[:, cls] = 5.0
        out[m] = lg
    return out


def test_routing_by_usability_and_inspection_when_no_sensor():
    tab = _logit_table(4)
    pc = PolicyConfig(routes={"both": "fusion_std", "vib_only": "cnn_vib", "cur_only": "fusion_masked"},
                      temperatures={"fusion_std@both": 1.0, "cnn_vib@vib_only": 1.0, "fusion_masked@cur_only": 1.0},
                      thresholds={"both": 0.0, "vib_only": 0.0, "cur_only": 0.0})
    usable = np.array([[1, 1], [1, 0], [0, 1], [0, 0]], bool)
    out = decide(pc, usable, lambda m, s, idx: tab[m][idx])
    assert list(out["route"]) == ["fusion_std", "cnn_vib", "fusion_masked", "none"]
    assert list(out["pred"]) == [1, 2, 0, INSPECT]
    assert out["reason"][3] == "no_usable_sensor"


def test_low_confidence_abstains_and_threshold_is_respected():
    lg = np.array([[2.0, 0, 0], [0.1, 0, 0]])
    pc = PolicyConfig(routes={"both": "m", "vib_only": "m", "cur_only": "m"},
                      temperatures={"m@both": 1.0}, thresholds={"both": 0.6, "vib_only": 0, "cur_only": 0})
    out = decide(pc, np.ones((2, 2), bool), lambda m, s, idx: lg[idx])
    assert out["pred"][0] == 0 and out["pred"][1] == INSPECT and out["reason"][1] == "low_confidence"
    out2 = decide(pc, np.ones((2, 2), bool), lambda m, s, idx: lg[idx], use_abstention=False)
    assert (out2["pred"] == 0).all()


def test_conflict_rule():
    n = 1
    tab = {"fusion_std": np.array([[5.0, 0, 0]]), "cnn_vib": np.array([[0, 9.0, 0]]), "cnn_cur": np.array([[0, 0, 9.0]])}
    pc = PolicyConfig(routes={"both": "fusion_std", "vib_only": "cnn_vib", "cur_only": "cnn_cur"},
                      temperatures={"fusion_std@both": 1.0, "cnn_vib@vib_only": 1.0, "cnn_cur@cur_only": 1.0},
                      thresholds={"both": 0.0, "vib_only": 0.0, "cur_only": 0.0}, conflict_enabled=True)
    out = decide(pc, np.ones((n, 2), bool), lambda m, s, idx: tab[m][idx])
    assert out["pred"][0] == INSPECT and out["reason"][0] == "conflicting_experts"


def test_calibration_respects_min_coverage(rng):
    n = 300
    y = rng.integers(0, 3, n)
    logits = rng.standard_normal((n, 3))
    logits[np.arange(n), y] += 1.0
    pc = calibrate_policy(lambda m, s: logits, y, 3, PC, ["cnn_vib", "cnn_cur", "fusion_std", "fusion_masked"])
    for s, log in pc.selection_log["thresholds"].items():
        chosen = [r for r in log if r["threshold"] == pc.thresholds[s]][0]
        assert chosen["coverage"] >= PC["min_coverage"]


def test_quality_checks_flag_observable_failures_not_clean(rng):
    L = 2048
    q = QualityChecker(PC["quality"], L).fit(rng.standard_normal((200, 1, L)), rng.standard_normal((200, 2, L)))
    x = rng.standard_normal((1, L))
    assert q.check_modality("vib", x, True) == []
    assert q.check_modality("vib", None, True) == ["unavailable"]
    assert q.check_modality("vib", x, False) == ["unavailable"]
    nanx = x.copy()
    nanx[0, 3] = np.nan
    assert "nonfinite" in q.check_modality("vib", nanx, True)
    assert "flatline" in q.check_modality("vib", np.full((1, L), 0.3), True)
    drop = x.copy()
    drop[0, 100:700] = 0
    assert "constant_run" in q.check_modality("vib", drop, True)
    assert "clipping" in q.check_modality("vib", np.clip(x, -0.5, 0.5), True)
    assert "bad_length" in q.check_modality("vib", x[:, :100], True)
    # moderate additive noise (10 dB SNR) is NOT detectable by these checks: documented limitation
    assert q.check_modality("vib", x + rng.standard_normal((1, L)) * np.sqrt(0.1), True) == []


def test_metric_denominators_with_inspections():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    p = np.array([0, 1, INSPECT, 0, 1, 0, INSPECT, 2, 2, 1])
    m = metrics(y, p, 3)
    assert m["coverage"] == pytest.approx(8 / 10)
    assert m["healthy_false_alarm_rate"] == pytest.approx(1 / 4)     # denominator = all healthy windows
    assert m["healthy_inspected_rate"] == pytest.approx(1 / 4)
    assert m["fault_recall"] == pytest.approx(4 / 6)                 # any fault vs healthy; inspect != recalled
    assert m["fault_missed_rate"] == pytest.approx(1 / 6)
    assert m["fault_inspected_rate"] == pytest.approx(1 / 6)
    assert m["recall_1"] == pytest.approx(1 / 3)                      # inspected OR window counts as a miss
    assert m["precision_1"] == pytest.approx(1 / 3)
    assert m["accuracy"] == pytest.approx(5 / 10)
    assert m["accepted_accuracy"] == pytest.approx(5 / 8)
    assert m["n_correct"] + m["n_wrong"] + m["n_inspect"] == 10


def test_cluster_bootstrap_resamples_bearings_not_windows():
    acc = {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.5}
    lab = {"a": 0, "b": 0, "c": 1, "d": 1}
    lo, hi = cluster_bootstrap_ci(acc, lab, n_boot=500)
    assert 0.5 <= lo <= hi <= 0.75 + 1e-9
