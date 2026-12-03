"""Compact 1D CNNs: unimodal models and a two-encoder fusion model.

Encoder (per modality): wide first conv (k=64, stride 8) -> 3 small conv blocks -> global
average pooling -> embed_dim. Fusion: separate vibration/current encoders; embeddings are
multiplied by the availability indicators and concatenated with them, then a small MLP head.
Standard fusion and sensor-masked fusion use this *identical* architecture; they differ only
in the training-time modality-mask distribution.
"""
from __future__ import annotations

import torch
from torch import nn


def _block(cin, cout, k, stride=1):
    return nn.Sequential(nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2, bias=False),
                         nn.BatchNorm1d(cout), nn.ReLU(inplace=True), nn.MaxPool1d(2))


class Encoder(nn.Module):
    def __init__(self, in_ch: int, embed_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(_block(in_ch, 16, 64, stride=8), _block(16, 32, 9), _block(32, 64, 9),
                                 nn.Conv1d(64, embed_dim, 9, padding=4, bias=False), nn.BatchNorm1d(embed_dim),
                                 nn.ReLU(inplace=True), nn.AdaptiveAvgPool1d(1))

    def forward(self, x):
        return self.net(x).flatten(1)


def _head(din, n_classes, dropout):
    return nn.Sequential(nn.Linear(din, 64), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(64, n_classes))


def _safe(x: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
    """Replace an unavailable modality by zeros (training mean in normalized units).
    torch.where (not multiplication) so NaN/Inf in absent inputs cannot propagate."""
    keep = avail.bool().view(-1, 1, 1) & torch.isfinite(x)
    return torch.where(keep, x, torch.zeros((), dtype=x.dtype, device=x.device))


class UniModel(nn.Module):
    def __init__(self, modality: str, n_classes: int, embed_dim=64, dropout=0.3):
        super().__init__()
        self.modality = modality
        self.encoder = Encoder(1 if modality == "vib" else 2, embed_dim)
        self.head = _head(embed_dim, n_classes, dropout)

    def forward(self, vib, cur, avail):
        x = vib if self.modality == "vib" else cur
        a = avail[:, 0] if self.modality == "vib" else avail[:, 1]
        return self.head(self.encoder(_safe(x, a)))


class FusionModel(nn.Module):
    def __init__(self, n_classes: int, embed_dim=64, dropout=0.3):
        super().__init__()
        self.enc_v = Encoder(1, embed_dim)
        self.enc_c = Encoder(2, embed_dim)
        self.head = _head(2 * embed_dim + 2, n_classes, dropout)

    def forward(self, vib, cur, avail):
        av, ac = avail[:, 0:1].float(), avail[:, 1:2].float()
        ev = self.enc_v(_safe(vib, avail[:, 0])) * av
        ec = self.enc_c(_safe(cur, avail[:, 1])) * ac
        return self.head(torch.cat([ev, ec, av, ac], dim=1))


def build_model(kind: str, n_classes: int, ncfg: dict) -> nn.Module:
    if kind == "cnn_vib":
        return UniModel("vib", n_classes, ncfg["embed_dim"], ncfg["dropout"])
    if kind == "cnn_cur":
        return UniModel("cur", n_classes, ncfg["embed_dim"], ncfg["dropout"])
    if kind in ("fusion_std", "fusion_masked", "fusion_masked_noiseaug"):
        return FusionModel(n_classes, ncfg["embed_dim"], ncfg["dropout"])
    raise ValueError(kind)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
