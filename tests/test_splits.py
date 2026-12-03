import numpy as np
import pandas as pd
import pytest

from motor_fault.config import load_config
from motor_fault.data.splits import SplitError, build_splits, make_outer_folds, window_subsets, bearing_table


def _manifest(n_per_class=(6, 12, 11)):
    rows = []
    for lab, n in enumerate(n_per_class):
        for b in range(n):
            bid = f"B{lab}{b:02d}"
            origin = "none" if lab == 0 else ("artificial" if b % 2 else "real")
            for cond in ("N15_M07_F10", "N09_M07_F10"):
                for r in (1, 2):
                    rows.append({"bearing_id": bid, "recording_id": f"{cond}_{bid}_{r}", "condition_id": cond,
                                 "label": lab, "damage_origin": origin, "included": True, "rep": r,
                                 "location": "x", "source_path": "x"})
    return pd.DataFrame(rows)


def _windows(man, per_rec=3):
    rows = []
    for i, r in enumerate(man.itertuples()):
        for w in range(per_rec):
            rows.append({"rec_idx": i, "window_idx": w, "start": w, "bearing_id": r.bearing_id,
                         "recording_id": r.recording_id, "condition_id": r.condition_id, "label": r.label})
    return pd.DataFrame(rows)


def test_folds_are_bearing_disjoint_and_cover_all_classes():
    man = _manifest()
    cfg = load_config(None, {"splits": {"n_outer_folds": 6}})
    sp = build_splits(man, cfg, ["h", "o", "i"])
    tests = [b for f in sp["folds"] for b in f["test"]]
    assert sorted(tests) == sorted(man["bearing_id"].unique())       # every bearing tested exactly once
    lab = dict(zip(man.bearing_id, man.label))
    for f in sp["folds"]:
        assert not (set(f["train"]) & set(f["val"]) | set(f["train"]) & set(f["test"]) | set(f["val"]) & set(f["test"]))
        assert {lab[b] for b in f["test"]} == {0, 1, 2}


def test_window_subsets_no_bearing_or_recording_overlap_and_protocol_b():
    man = _manifest()
    cfg = load_config(None, {"splits": {"n_outer_folds": 6}})
    sp = build_splits(man, cfg, ["h", "o", "i"])
    w = _windows(man)
    for prot in ("A", "B"):
        sub = window_subsets(w, sp["folds"][0], prot, "N09_M07_F10", 2, 0)
        for a in sub:
            for b in sub:
                if a < b:
                    assert not set(w.bearing_id[sub[a]]) & set(w.bearing_id[sub[b]])
                    assert not set(w.recording_id[sub[a]]) & set(w.recording_id[sub[b]])
        assert w.groupby("rec_idx").size().max() == 3
        assert w.iloc[sub["train"]].groupby("rec_idx").size().max() <= 2   # train cap per recording
        if prot == "B":
            assert (w.condition_id[sub["train"]] != "N09_M07_F10").all()
            assert (w.condition_id[sub["val"]] != "N09_M07_F10").all()
            assert (w.condition_id[sub["test"]] == "N09_M07_F10").all()


def test_impossible_splits_are_detected():
    man = _manifest((2, 4, 4))
    with pytest.raises(SplitError):
        make_outer_folds(bearing_table(man), 3, 0)          # 3 folds but only 2 healthy bearings
    man = _manifest((3, 3, 3))
    cfg = load_config(None, {"splits": {"n_outer_folds": 3, "val_bearings_per_class":
                                        {"healthy": 2, "outer_ring": 1, "inner_ring": 1}}})
    with pytest.raises(SplitError):
        build_splits(man, cfg, ["healthy", "outer_ring", "inner_ring"])  # no healthy left for training
    man = _manifest((3, 3, 0))
    with pytest.raises(SplitError):
        build_splits(man, load_config(None, {"splits": {"n_outer_folds": 3}}), ["h", "o", "i"])  # class missing
