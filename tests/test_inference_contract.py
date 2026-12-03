"""Regression tests for the inference input contract (src/motor_fault/inference/bundle.py).

A tiny SYNTHETIC run (fixture) provides a real bundle; nothing here is diagnostic evidence.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from motor_fault.__main__ import main
from motor_fault.config import load_config
from motor_fault.data.paderborn import read_recording
from motor_fault.evaluation.experiment import prepare, run_dir
from motor_fault.inference.bundle import Bundle, InputContractError, ShortRecordingError
from motor_fault.policy.router import INSPECT, decide
from motor_fault.training.neural import state_avail

CFG = {"name": "t", "dataset": {"kind": "synthetic", "raw_root": "raw",
                                "synthetic": {"n_bearings_per_class": 3, "n_recordings": 1, "duration_s": 0.5, "fs": 64000}},
       "preprocessing": {"window_s": 0.064, "max_train_windows_per_recording": 3, "cache_root": "cache"},
       "splits": {"n_outer_folds": 3, "val_bearings_per_class": {"healthy": 1, "outer_ring": 1, "inner_ring": 1}},
       "feature_model": {"n_estimators": 10, "grid": [{"max_depth": 4, "max_features": "sqrt"}]},
       "neural": {"max_epochs": 1, "patience": 1, "seeds": [0], "threads": 2, "batch_size": 32},
       "disturbances": {"snr_db": [0], "clip_levels": [0.5]},
       "protocols": ["A"], "output_root": "out", "benchmark": {"warmup": 1, "iters": 3, "threads": 1}}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("contract")
    old = os.getcwd()
    os.chdir(d)
    try:
        (d / "c.yaml").write_text(yaml.safe_dump(CFG))
        for cmd in ("audit-data", "prepare", "train", "calibrate"):
            main([cmd, "--config", "c.yaml", *(["--folds", "0"] if cmd in ("train", "calibrate") else [])])
        cfg = load_config("c.yaml")
        store, *_ = prepare(cfg)
        b = Bundle(run_dir(cfg), "A", 0, 0, models=["cnn_vib", "cnn_cur", "fusion_std", "fusion_masked"])
        v, c = store.get(np.arange(6))
        yield {"dir": d, "bundle": b, "store": store, "v": v, "c": c}
    finally:
        os.chdir(old)


def _reference_predict(b, v, c, va=True, ca=True):
    """The pre-contract algorithm for valid, correctly shaped inputs (vib/cur may be None)."""
    n = len(v) if v is not None else len(c)
    vv = v if v is not None else np.full((n, 1, b.win), np.nan, np.float32)
    cc = c if c is not None else np.full((n, 2, b.win), np.nan, np.float32)
    avail = np.zeros((n, 2), np.float32)
    avail[:, 0] = float(v is not None and va)
    avail[:, 1] = float(c is not None and ca)
    usable, _, _ = b.qc.check_batch(vv, cc, avail)
    with np.errstate(invalid="ignore"):
        z = b.std.transform(np.concatenate([vv, cc], axis=1).astype(np.float32))

    def fn(m, s, idx):
        with torch.no_grad():
            return b.models[m](torch.from_numpy(z[:, :1]), torch.from_numpy(z[:, 1:]),
                               torch.from_numpy(state_avail(n, s))).numpy()[idx]
    out = decide(b.policy, usable, fn)
    return list(zip(out["pred"].tolist(), out["route"].tolist(), out["reason"].tolist()))


def _triples(b, res):
    return [((b.class_names.index(r["predicted_class"]) if r["predicted_class"] is not None else INSPECT),
             r["route"], r["reason"]) for r in res]


# ------------------------------------------------------------------ predict_windows
def test_valid_inputs_unchanged_against_pre_contract_algorithm(env):
    b, v, c = env["bundle"], env["v"], env["c"]
    for args, kw in (((v, c), {}), ((None, c), {}), ((v, None), {}), ((v, c), {"va": False}), ((v, c), {"ca": False})):
        ref = _reference_predict(b, *args, **kw)
        got = b.predict_windows(*args, kw.get("va", True), kw.get("ca", True))
        assert _triples(b, got) == ref


def test_both_sensors_absent_gives_structured_inspection(env):
    b = env["bundle"]
    res = b.predict_windows(None, None)
    assert len(res) == 1 and res[0]["status"] == "inspection_required"
    assert res[0]["reason"] == "no_usable_sensor" and res[0]["predicted_class"] is None
    assert res[0]["sensor_quality_flags"] == {"vibration": ["unavailable"], "current": ["unavailable"]}
    assert len(b.predict_windows(None, None, n_requests=4)) == 4
    assert b.predict_windows(None, None, n_requests=0) == []
    with pytest.raises(InputContractError):
        b.predict_windows(None, None, n_requests=-1)


def test_n_requests_must_match_delivered_batch(env):
    b, v, c = env["bundle"], env["v"], env["c"]
    assert len(b.predict_windows(v, c, n_requests=len(v))) == len(v)
    with pytest.raises(InputContractError, match="contradicts"):
        b.predict_windows(v, c, n_requests=len(v) + 1)


@pytest.mark.parametrize("value", [2.8, -0.5, -1, float("nan"), float("inf"), "3", True])
def test_invalid_request_count_is_rejected_with_or_without_inputs(env, value):
    b, v, c = env["bundle"], env["v"], env["c"]
    for vib, cur in ((None, None), (v, c)):
        with pytest.raises(InputContractError, match="nonnegative integer"):
            b.predict_windows(vib, cur, n_requests=value)


def test_numpy_integer_request_count(env):
    assert len(env["bundle"].predict_windows(None, None, n_requests=np.int64(2))) == 2


@pytest.mark.parametrize("cut, flag", [(1, "bad_length"), (None, "unavailable")])
def test_short_or_empty_vibration_falls_back_to_current(env, cut, flag):
    b, v, c = env["bundle"], env["v"], env["c"]
    bad = v[:, :, :-cut] if cut else v[:, :, :0]
    res = b.predict_windows(bad, c)
    assert len(res) == len(c)
    assert all(r["sensor_quality_flags"]["vibration"] == [flag] for r in res)
    assert all(r["usable_state"] in ("cur_only", "none") for r in res)
    # identical to delivering no vibration at all (same current-only route and decision)
    assert _triples(b, res) == _triples(b, b.predict_windows(None, c))


def test_short_current_falls_back_to_vibration(env):
    b, v, c = env["bundle"], env["v"], env["c"]
    res = b.predict_windows(v, c[:, :, :10])
    assert all(r["sensor_quality_flags"]["current"] == ["bad_length"] for r in res)
    assert _triples(b, res) == _triples(b, b.predict_windows(v, None))


def test_nonfinite_modality_is_flagged_and_other_used(env):
    b, v, c = env["bundle"], env["v"], env["c"]
    vn = v.copy()
    vn[:, 0, 5] = np.nan
    res = b.predict_windows(vn, c)
    assert all("nonfinite" in r["sensor_quality_flags"]["vibration"] for r in res)
    assert _triples(b, res) == _triples(b, b.predict_windows(None, c))


def test_structural_errors_raise_before_combining(env):
    b, v, c = env["bundle"], env["v"], env["c"]
    with pytest.raises(InputContractError, match="batch sizes differ"):
        b.predict_windows(v[:3], c)                    # never truncated / re-aligned
    with pytest.raises(InputContractError, match="channel"):
        b.predict_windows(v, c[:, :1])                 # current needs 2 channels
    with pytest.raises(InputContractError, match="expected shape"):
        b.predict_windows(v[:, 0], c)                  # missing channel axis
    with pytest.raises(InputContractError, match="not numeric"):
        b.predict_windows(np.array([["a"]], dtype=object), None)
    with pytest.raises(InputContractError, match="vib_available"):
        b.predict_windows(v, c, vib_available=np.ones(len(v) + 1, bool))


def test_per_window_availability_vector(env):
    b, v, c = env["bundle"], env["v"], env["c"]
    va = np.zeros(len(v), bool)
    va[0] = True
    res = b.predict_windows(v, c, vib_available=va)
    assert res[0]["sensor_availability"]["vibration"] is True
    assert all(r["sensor_availability"]["vibration"] is False for r in res[1:])


# ------------------------------------------------------------------ raw recordings
def test_raw_windows_match_training_cache_exactly(env):
    """Inference windowing = cache windowing (same decimation, 10 ms edge trim, window grid)."""
    b, store = env["bundle"], env["store"]
    r0 = store.recs.iloc[0]
    rec = read_recording(r0["source_path"])
    wv, wc = b.windows_from_raw(rec.vibration, rec.current, rec.fs)
    rows = np.flatnonzero(store.windows["rec_idx"].to_numpy() == r0["rec_idx"])
    v, c = store.get(rows)
    k = len(rows)
    assert len(wv) >= k
    np.testing.assert_array_equal(wv[:k], v)
    np.testing.assert_array_equal(wc[:k], c)


def test_short_raw_recording(env):
    b = env["bundle"]
    need = b.min_raw_samples(64000)
    with pytest.raises(ShortRecordingError, match=str(need)):
        b.windows_from_raw(np.ones((1, 100)), np.ones((2, 100)), 64000)
    out = b.predict_recording(np.ones((1, 100)), np.ones((2, 100)), 64000)
    assert out["windows"] == [] and out["summary"]["recording_status"] == "inspection_required"
    assert out["summary"]["reason"] == "recording_too_short"
    wv, wc = b.windows_from_raw(np.random.default_rng(0).standard_normal((1, need)),
                                np.random.default_rng(1).standard_normal((2, need)), 64000)
    assert wv.shape == (1, 1, b.win) and wc.shape == (1, 2, b.win)


@pytest.mark.parametrize("fs", [16000, 32000, 64000])
def test_raw_minimum_is_exact_for_polyphase_output_length(env, fs):
    b = env["bundle"]
    n = b.min_raw_samples(fs)
    v, c = b.windows_from_raw(np.ones((1, n)), np.ones((2, n)), fs)
    assert v.shape == (1, 1, b.win) and c.shape == (1, 2, b.win)
    with pytest.raises(ShortRecordingError):
        b.windows_from_raw(np.ones((1, n - 1)), np.ones((2, n - 1)), fs)


def test_bundle_version_distinguishes_active_config_from_reused_model_sources(env):
    from motor_fault.config import fingerprint
    b = env["bundle"]
    # Simulate the metadata of an expert reused from another training run.
    ck = b.root / "protocol_A/fold_0/seed_0/cnn_vib.pt"
    original = ck.read_bytes()
    blob = torch.load(ck, weights_only=True)
    blob["meta"]["config_fingerprint"] = "source-training-run"
    try:
        torch.save(blob, ck)
        loaded = Bundle(b.root, models=["cnn_vib", "cnn_cur", "fusion_std", "fusion_masked"])
        assert loaded.version["config_fingerprint"] == fingerprint(loaded.cfg)
        assert loaded.version["model_source_config_fingerprints"]["cnn_vib"] == "source-training-run"
    finally:
        ck.write_bytes(original)


def test_sampling_rate_validation(env):
    b = env["bundle"]
    x1, x2 = np.zeros((1, 40000)), np.zeros((2, 40000))
    for bad in (44100, 0, -64000, float("nan"), "abc"):
        with pytest.raises(InputContractError):
            b.windows_from_raw(x1, x2, bad)
    wv, _ = b.windows_from_raw(x1, x2, 32000)          # integer ratio 2 is accepted
    assert wv.shape[1:] == (1, b.win)


def test_raw_structural_errors(env):
    b = env["bundle"]
    with pytest.raises(InputContractError, match="different lengths"):
        b.windows_from_raw(np.zeros((1, 30000)), np.zeros((2, 29000)), 64000)
    with pytest.raises(InputContractError, match="raw shape"):
        b.windows_from_raw(np.zeros((1, 30000)), np.zeros((3, 30000)), 64000)
    with pytest.raises(InputContractError, match="no raw signal"):
        b.windows_from_raw(None, None, 64000)


def test_raw_nonfinite_modality_does_not_block_other(env):
    b, store = env["bundle"], env["store"]
    rec = read_recording(store.recs.iloc[0]["source_path"])
    vib = rec.vibration.copy()
    vib[0, 1000] = np.inf
    out = b.predict_recording(vib, rec.current, rec.fs)
    assert out["windows"] and all("nonfinite" in w["sensor_quality_flags"]["vibration"] for w in out["windows"])
    assert all(w["usable_state"] in ("cur_only", "none") for w in out["windows"])


@pytest.mark.parametrize("dv, dc", [(True, False), (False, True), (True, True)])
def test_predict_recording_drop_options(env, dv, dc):
    b, store = env["bundle"], env["store"]
    rec = read_recording(store.recs.iloc[0]["source_path"])
    out = b.predict_recording(rec.vibration, rec.current, rec.fs, drop_vibration=dv, drop_current=dc)
    n = len(b.windows_from_raw(rec.vibration, rec.current, rec.fs)[0])
    assert len(out["windows"]) == n > 0
    for w in out["windows"]:
        assert w["sensor_availability"] == {"vibration": not dv, "current": not dc}
    if dv and dc:
        assert all(w["reason"] == "no_usable_sensor" for w in out["windows"])
        assert out["summary"]["recording_status"] == "inspection_required"


def test_cli_predict_with_both_sensors_dropped(env, capsys):
    d = env["dir"]
    old = os.getcwd()
    os.chdir(d)
    try:
        mat = Path(env["store"].recs.iloc[0]["source_path"])
        rc = main(["predict", "--config", "c.yaml", "--mat", str(mat), "--drop-vibration", "--drop-current", "--out", "p.json"])
        assert rc in (None, 0)
        out = json.loads((d / "p.json").read_text())
        assert out["simulated_drop"] == {"vibration": True, "current": True}
        assert out["summary"]["n_windows"] > 0 and out["summary"]["n_accepted"] == 0
    finally:
        os.chdir(old)
