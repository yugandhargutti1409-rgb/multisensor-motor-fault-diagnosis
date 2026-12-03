"""Bearing-grouped outer folds with bearing-disjoint inner validation.

Outer protocol: stratified grouped K-fold over *bearings* (default K=6 -> each fold holds out
~1 healthy, 2 outer-ring, 1-2 inner-ring bearings), stratified by class and by damage origin
(artificial / real) so that every test fold contains every class. With only 6 healthy
bearings, leave-one-bearing-out (29 folds x 4 networks x seeds) is not affordable on the
available CPU; the grouped K-fold keeps whole bearings out of training, which is the
property that matters for leakage. Per-bearing results are still reported for every bearing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import fingerprint


class SplitError(RuntimeError):
    pass


def bearing_table(man: pd.DataFrame) -> pd.DataFrame:
    b = man[man["included"]].groupby("bearing_id").agg(label=("label", "first"),
                                                        damage_origin=("damage_origin", "first")).reset_index()
    return b.sort_values("bearing_id").reset_index(drop=True)


def make_outer_folds(bearings: pd.DataFrame, n_folds: int, seed: int) -> list[list[str]]:
    """Deal bearings round-robin over folds, stratum by stratum (class x damage origin), with the
    round-robin pointer continuing across strata so fold sizes stay balanced."""
    rng = np.random.default_rng(seed)
    if n_folds > bearings.groupby("label").size().min():
        raise SplitError(f"{n_folds} folds requested but the rarest class has only "
                         f"{bearings.groupby('label').size().min()} bearings; a test fold would lack a class")
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    offset = 0
    for (_, _), g in bearings.groupby(["label", "damage_origin"], sort=True):
        ids = g["bearing_id"].tolist()
        rng.shuffle(ids)
        for i, b in enumerate(ids):
            folds[(offset + i) % n_folds].append(b)
        offset += len(ids)
    return [sorted(f) for f in folds]


def choose_validation(train_bearings: pd.DataFrame, per_class: dict, class_names: list[str], seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    val = []
    for ci, cname in enumerate(class_names):
        pool = train_bearings[train_bearings["label"] == ci]
        k = int(per_class.get(cname, 1))
        if len(pool) < k + 1:
            raise SplitError(f"class {cname}: {len(pool)} training bearings, cannot hold out {k} for "
                             "validation and keep >=1 for training")
        # alternate damage origin where possible so validation is not all-artificial
        ids = []
        for origin, g in pool.groupby("damage_origin"):
            gid = g["bearing_id"].tolist()
            rng.shuffle(gid)
            ids.append(gid)
        picked = []
        while len(picked) < k:
            for lst in ids:
                if lst and len(picked) < k:
                    picked.append(lst.pop())
        val.extend(sorted(picked))
    return val


def build_splits(man: pd.DataFrame, cfg: dict, class_names: list[str]) -> dict:
    sc = cfg["splits"]
    bt = bearing_table(man)
    n_classes = len(class_names)
    present = set(bt["label"])
    if present != set(range(n_classes)):
        raise SplitError(f"classes present {sorted(present)} != expected {list(range(n_classes))}")
    folds = make_outer_folds(bt, sc["n_outer_folds"], cfg["seed"])
    out = {"folds": []}
    for k, test_b in enumerate(folds):
        rest = bt[~bt["bearing_id"].isin(test_b)]
        val_b = choose_validation(rest, sc["val_bearings_per_class"], class_names, cfg["seed"] + 101 * (k + 1))
        train_b = sorted(set(rest["bearing_id"]) - set(val_b))
        fold = {"fold": k, "train": train_b, "val": val_b, "test": test_b}
        check_fold(fold, bt, n_classes)
        out["folds"].append(fold)
    out["heldout_condition"] = sc.get("heldout_condition")
    out["fingerprint"] = fingerprint(out["folds"])
    return out


def check_fold(fold: dict, bt: pd.DataFrame, n_classes: int) -> None:
    tr, va, te = set(fold["train"]), set(fold["val"]), set(fold["test"])
    if tr & va or tr & te or va & te:
        raise SplitError(f"fold {fold['fold']}: bearing overlap between splits")
    lab = dict(zip(bt["bearing_id"], bt["label"]))
    for name, s in (("train", tr), ("val", va)):
        miss = set(range(n_classes)) - {lab[b] for b in s}
        if miss:
            raise SplitError(f"fold {fold['fold']}: {name} split lacks classes {sorted(miss)}")
    if not te:
        raise SplitError(f"fold {fold['fold']}: empty test split")


def window_subsets(windows: pd.DataFrame, fold: dict, protocol: str, heldout_condition: str | None,
                   max_train_per_rec: int | None, seed: int) -> dict[str, np.ndarray]:
    """Window-table row indices for train/val/test under protocol A or B."""
    w = windows
    cond = w["condition_id"].to_numpy()
    if protocol == "A":
        fit_mask = np.ones(len(w), bool)
        test_mask = np.ones(len(w), bool)
    elif protocol == "B":
        if heldout_condition is None:
            raise SplitError("protocol B requires splits.heldout_condition")
        fit_mask = cond != heldout_condition
        test_mask = cond == heldout_condition
    else:
        raise ValueError(protocol)
    b = w["bearing_id"].to_numpy()
    tr = np.where(np.isin(b, fold["train"]) & fit_mask)[0]
    va = np.where(np.isin(b, fold["val"]) & fit_mask)[0]
    te = np.where(np.isin(b, fold["test"]) & test_mask)[0]
    if max_train_per_rec:
        rng = np.random.default_rng(seed)
        sub = w.iloc[tr].copy()
        sub["_r"] = rng.random(len(sub))
        sub["_rank"] = sub.groupby("rec_idx")["_r"].rank(method="first")
        tr = sub.index[sub["_rank"] <= max_train_per_rec].to_numpy()
    out = {"train": np.sort(tr), "val": np.sort(va), "test": np.sort(te)}
    assert_disjoint(w, out)
    if protocol == "B":
        for s in ("train", "val"):
            if (cond[out[s]] == heldout_condition).any():
                raise SplitError("held-out condition leaked into training/validation")
    return out


def assert_disjoint(w: pd.DataFrame, subsets: dict[str, np.ndarray]) -> None:
    keys = list(subsets)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, c = subsets[keys[i]], subsets[keys[j]]
            for col in ("bearing_id", "recording_id"):
                inter = set(w[col].to_numpy()[a]) & set(w[col].to_numpy()[c])
                if inter:
                    raise SplitError(f"{col} overlap between {keys[i]} and {keys[j]}: {sorted(inter)[:5]}")
