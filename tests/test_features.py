import numpy as np
import pytest

from motor_fault.features.extract import BASE_FEATURES, channel_features

EDGES = [0, 1000, 4000, 8000]
FS = 16000.0


def _f(x):
    return dict(zip(BASE_FEATURES, channel_features(np.atleast_2d(x), FS, EDGES)[0]))


def test_sine_reference_values():
    t = np.arange(4096) / FS
    f = _f(3.0 * np.sin(2 * np.pi * 500 * t))
    assert f["rms"] == pytest.approx(3 / np.sqrt(2), rel=1e-3)
    assert f["crest"] == pytest.approx(np.sqrt(2), rel=1e-3)
    assert f["kurt"] == pytest.approx(1.5, rel=1e-2)
    assert f["dom_freq"] == pytest.approx(500, abs=FS / 4096)
    assert f["spec_entropy"] < 0.2


@pytest.mark.parametrize("x", [np.zeros(512), np.full(512, 7.0)])
def test_degenerate_constant_and_zero_signals_are_finite(x):
    out = channel_features(np.atleast_2d(x), FS, EDGES)
    assert np.all(np.isfinite(out))
    f = dict(zip(BASE_FEATURES, out[0]))
    assert f["std"] == 0 and f["skew"] == 0 and f["kurt"] == 0 and f["spec_entropy"] == 0 and f["dom_freq"] == 0
    assert out[0, len(BASE_FEATURES):].sum() == 0


def test_short_and_nonfinite_inputs_raise():
    with pytest.raises(ValueError):
        channel_features(np.ones((1, 3)), FS, EDGES)
    x = np.ones((1, 64))
    x[0, 3] = np.inf
    with pytest.raises(ValueError):
        channel_features(x, FS, EDGES)


def test_white_noise_entropy_high_and_bands_sum_to_one(rng):
    out = channel_features(rng.standard_normal((4, 4096)), FS, EDGES)
    f = out[:, BASE_FEATURES.index("spec_entropy")]
    assert (f > 0.9).all()
    np.testing.assert_allclose(out[:, len(BASE_FEATURES):].sum(1), 1.0, atol=1e-6)
