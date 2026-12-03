"""Training loop for the CNN models, with whole-modality masking for sensor-masked fusion.

Whole-modality masking (fusion_masked): each training example independently draws a state
  both present    p = mask_probs.both
  vibration absent p = mask_probs.vib_missing
  current absent   p = mask_probs.cur_missing
so at least one modality is always present. An absent modality is set to exact zeros in
normalized units and its availability indicator to 0. This is distinct from sample-level
dropout (nn.Dropout in the head acts on hidden units, not on sensors).

Checkpoint selection (validation split only):
  cnn_vib / cnn_cur / fusion_std : validation macro-F1 with the model's sensors present
  fusion_masked*                 : mean validation macro-F1 over {both, vib-only, cur-only}
"""
from __future__ import annotations

import copy
import os
import io
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from ..models.cnn import build_model, n_params

STATES = {"both": (1, 1), "vib_only": (1, 0), "cur_only": (0, 1)}


def set_determinism(seed: int, threads: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    # MOTOR_FAULT_THREADS overrides the configured thread count (speed only; recorded in train_info).
    torch.set_num_threads(int(os.environ.get("MOTOR_FAULT_THREADS", threads)))
    torch.use_deterministic_algorithms(True, warn_only=True)


def sample_masks(n: int, probs: dict, rng: np.random.Generator) -> np.ndarray:
    p = np.array([probs["both"], probs["vib_missing"], probs["cur_missing"]], dtype=float)
    s = rng.choice(3, size=n, p=p / p.sum())
    avail = np.ones((n, 2), dtype=np.float32)
    avail[s == 1, 0] = 0
    avail[s == 2, 1] = 0
    return avail


@torch.no_grad()
def predict_logits(model: nn.Module, vib, cur, avail, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(vib), batch):
        out.append(model(torch.from_numpy(np.ascontiguousarray(vib[i:i + batch])),
                         torch.from_numpy(np.ascontiguousarray(cur[i:i + batch])),
                         torch.from_numpy(np.ascontiguousarray(avail[i:i + batch]))).numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


def state_avail(n: int, state: str) -> np.ndarray:
    a = np.zeros((n, 2), np.float32)
    a[:, 0], a[:, 1] = STATES[state]
    return a


SELECTION_RULES = ("default", "all_states", "clean_only")


def selection_states(kind: str, rule: str = "default") -> list[str]:
    """Validation states whose mean macro-F1 selects the checkpoint (early stopping).

    default    : the rule of the original study: masked fusion -> mean over (both, vib_only,
                 cur_only); every other model -> both sensors present only. NOTE: the masked vs
                 standard fusion comparison therefore differs in training-time masking AND in the
                 checkpoint-selection objective.
    all_states : every FUSION model uses the mean over the three states (matched-selection ablation).
    clean_only : every model uses the both-present state only (alternative matched ablation).
    Unimodal CNNs have a single meaningful state and always use 'both'.
    """
    if rule not in SELECTION_RULES:
        raise ValueError(f"neural.checkpoint_selection must be one of {SELECTION_RULES}, got {rule!r}")
    three = ["both", "vib_only", "cur_only"]
    if rule == "clean_only" or not kind.startswith("fusion"):
        return ["both"]
    if rule == "all_states":
        return three
    return three if kind.startswith("fusion_masked") else ["both"]


def val_score(kind, model, vib, cur, y, n_classes, rule: str = "default") -> tuple[float, dict]:
    states = selection_states(kind, rule)
    scores = {}
    for st in states:
        pred = predict_logits(model, vib, cur, state_avail(len(y), st)).argmax(1)
        scores[st] = float(f1_score(y, pred, average="macro", labels=list(range(n_classes)), zero_division=0))
    return float(np.mean(list(scores.values()))), scores


def train_model(kind: str, data: dict, n_classes: int, ncfg: dict, seed: int, lr: float, log=print):
    """data: dict with vib_tr, cur_tr, y_tr, vib_va, cur_va, y_va (normalized float32 arrays)."""
    set_determinism(seed, ncfg["threads"])
    model = build_model(kind, n_classes, ncfg)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=ncfg["weight_decay"])
    counts = np.bincount(data["y_tr"], minlength=n_classes).astype(float)
    w = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    rng = np.random.default_rng(seed + 7)
    n = len(data["y_tr"])
    best_s, best_state, best_ep, hist, bad = -1.0, None, -1, [], 0
    t0 = time.time()
    for ep in range(ncfg["max_epochs"]):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, ncfg["batch_size"]):
            idx = np.sort(perm[i:i + ncfg["batch_size"]])
            if len(idx) < 2:
                continue
            v = torch.from_numpy(data["vib_tr"][idx])
            c = torch.from_numpy(data["cur_tr"][idx])
            if kind.startswith("fusion_masked"):
                a = torch.from_numpy(sample_masks(len(idx), ncfg["mask_probs"], rng))
            else:
                a = torch.ones(len(idx), 2)
            if kind == "fusion_masked_noiseaug":  # separate ablation, not the default model
                snr_db = torch.from_numpy(rng.uniform(-5, 20, size=(len(idx), 1, 1)).astype(np.float32))
                on = torch.from_numpy((rng.random((len(idx), 1, 1)) < 0.5).astype(np.float32))
                for x in (v, c):
                    pw = x.var(dim=2, keepdim=True)
                    x += on * torch.randn_like(x) * torch.sqrt(pw / 10 ** (snr_db / 10))
            y = torch.from_numpy(data["y_tr"][idx]).long()
            opt.zero_grad()
            loss = loss_fn(model(v, c, a), y)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        s, per_state = val_score(kind, model, data["vib_va"], data["cur_va"], data["y_va"], n_classes,
                                 ncfg.get("checkpoint_selection", "default"))
        hist.append({"epoch": ep, "train_loss": tot / n, "val_score": s, **{f"val_f1_{k}": v for k, v in per_state.items()},
                     "elapsed_s": time.time() - t0})
        log(f"    {kind} lr={lr:g} seed={seed} ep{ep:02d} loss={tot / n:.4f} val={s:.4f} {per_state}")
        if s > best_s + 1e-6:
            best_s, best_state, best_ep, bad = s, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= ncfg["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    info = {"kind": kind, "seed": seed, "lr": lr, "best_epoch": best_ep, "best_val_score": best_s,
            "epochs_run": len(hist), "n_params": n_params(model), "train_time_s": time.time() - t0,
            "n_train": int(n), "n_val": int(len(data["y_va"])), "torch_threads": torch.get_num_threads(),
            "checkpoint_selection": ncfg.get("checkpoint_selection", "default"),
            "selection_states": selection_states(kind, ncfg.get("checkpoint_selection", "default")),
            "history": hist}
    return model, info


def save_checkpoint(path, model: nn.Module, meta: dict):
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path, n_classes: int | None = None):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    meta = blob["meta"]
    model = build_model(meta["kind"], n_classes or meta["n_classes"], meta["ncfg"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, meta


def serialized_size(model: nn.Module) -> int:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell()
