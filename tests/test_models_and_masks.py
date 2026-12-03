import numpy as np
import torch

from motor_fault.config import load_config
from motor_fault.models.cnn import build_model, n_params
from motor_fault.training.neural import load_checkpoint, sample_masks, save_checkpoint

NC = load_config(None)["neural"]
L = 2048


def _inputs(n=4):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, 1, L, generator=g), torch.randn(n, 2, L, generator=g)


def test_output_shapes_and_identical_fusion_architectures():
    v, c = _inputs()
    a = torch.ones(4, 2)
    for k in ("cnn_vib", "cnn_cur", "fusion_std", "fusion_masked"):
        m = build_model(k, 3, NC).eval()
        assert m(v, c, a).shape == (4, 3)
    assert n_params(build_model("fusion_std", 3, NC)) == n_params(build_model("fusion_masked", 3, NC))


def test_mask_distribution_and_at_least_one_modality(rng):
    a = sample_masks(20000, {"both": 0.5, "vib_missing": 0.25, "cur_missing": 0.25}, rng)
    assert (a.sum(1) >= 1).all()
    np.testing.assert_allclose([(a.sum(1) == 2).mean(), (a[:, 0] == 0).mean(), (a[:, 1] == 0).mean()],
                               [0.5, 0.25, 0.25], atol=0.02)


def test_unavailable_modality_has_no_effect_and_nan_does_not_propagate():
    torch.manual_seed(0)
    m = build_model("fusion_masked", 3, NC).eval()
    v, c = _inputs()
    a = torch.tensor([[1.0, 0.0]] * 4)
    with torch.no_grad():
        ref = m(v, c, a)
        c_nan = torch.full_like(c, float("nan"))
        out_nan = m(v, c_nan, a)
        out_other = m(v, torch.randn_like(c) * 100, a)
    assert torch.isfinite(out_nan).all()
    torch.testing.assert_close(ref, out_nan)
    torch.testing.assert_close(ref, out_other)          # absent modality content is ignored
    with torch.no_grad():
        both_missing = m(torch.full_like(v, float("nan")), c_nan, torch.zeros(4, 2))
    assert torch.isfinite(both_missing).all()           # numerically safe; the policy still abstains


def test_availability_indicator_changes_output():
    torch.manual_seed(0)
    m = build_model("fusion_masked", 3, NC).eval()
    v, c = _inputs()
    with torch.no_grad():
        assert not torch.allclose(m(v, c, torch.ones(4, 2)), m(v, c, torch.tensor([[1.0, 0.0]] * 4)))


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    m = build_model("fusion_std", 3, NC).eval()
    v, c = _inputs()
    a = torch.ones(4, 2)
    save_checkpoint(tmp_path / "m.pt", m, {"kind": "fusion_std", "n_classes": 3, "ncfg": NC})
    m2, meta = load_checkpoint(tmp_path / "m.pt")
    with torch.no_grad():
        torch.testing.assert_close(m(v, c, a), m2(v, c, a))
    assert meta["kind"] == "fusion_std"
