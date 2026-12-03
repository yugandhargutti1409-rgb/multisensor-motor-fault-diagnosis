"""Conventional feature baselines: random forest on per-modality features.

Random forest chosen as default: no feature scaling needed, robust to heterogeneous feature
ranges, few sensitive hyperparameters. Bounded validation search over the 4-point grid in
config feature_model.grid, selected by validation macro-F1, fit on the training split only.
For the combined model, a missing modality's features are imputed with the TRAINING mean
(fit on training data only); this is reported as naive imputation, not as observed data.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from .extract import modality_features


def extract_all(vib: np.ndarray, cur: np.ndarray, fs: float, band_edges) -> dict[str, np.ndarray]:
    fv, nv = modality_features(vib, fs, band_edges, "vib")
    fc, nc = modality_features(cur, fs, band_edges, "cur")
    return {"vib": fv, "cur": fc, "vib_names": nv, "cur_names": nc}


class FeatureModel:
    def __init__(self, modality: str, n_classes: int, n_estimators: int, params: dict, seed: int):
        assert modality in ("vib", "cur", "both")
        self.modality, self.n_classes = modality, n_classes
        self.clf = RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced",
                                          random_state=seed, n_jobs=-1, **params)
        self.params = params
        self.train_mean: dict[str, np.ndarray] = {}

    def _assemble(self, F: dict, avail_v: np.ndarray | None = None, avail_c: np.ndarray | None = None):
        parts = []
        for m, av in (("vib", avail_v), ("cur", avail_c)):
            if self.modality not in (m, "both"):
                continue
            x = F[m].copy()
            if av is not None:
                x[~av] = self.train_mean[m]
            parts.append(x)
        return np.concatenate(parts, axis=1)

    def fit(self, F: dict, y: np.ndarray):
        self.train_mean = {m: F[m].mean(0) for m in ("vib", "cur")}
        self.clf.fit(self._assemble(F), y)
        return self

    def predict_proba(self, F: dict, avail_v=None, avail_c=None) -> np.ndarray:
        p = self.clf.predict_proba(self._assemble(F, avail_v, avail_c))
        full = np.zeros((p.shape[0], self.n_classes))
        full[:, self.clf.classes_] = p
        return full


def fit_with_search(modality, Ftr, ytr, Fva, yva, n_classes, cfg_fm, seed):
    best, best_s, log = None, -1.0, []
    for params in cfg_fm["grid"]:
        m = FeatureModel(modality, n_classes, cfg_fm["n_estimators"], params, seed).fit(Ftr, ytr)
        s = f1_score(yva, m.predict_proba(Fva).argmax(1), average="macro", labels=list(range(n_classes)), zero_division=0)
        log.append({"params": params, "val_macro_f1": float(s)})
        if s > best_s:
            best, best_s = m, s
    return best, log
