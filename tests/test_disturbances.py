import numpy as np

from motor_fault.config import load_config
from motor_fault.disturbances.engine import Scenario, add_noise_snr, apply_scenario, build_scenarios


def _data(rng, n=6, L=1024):
    return rng.standard_normal((n, 1, L)).astype(np.float32) + 2.0, rng.standard_normal((n, 2, L)).astype(np.float32)


def test_snr_is_exact_against_documented_reference(rng):
    x = rng.standard_normal((2, 4096)) * 3 + 10           # DC offset must not count as signal power
    for snr in (20, 5, 0, -5):
        y, ach = add_noise_snr(x, snr, rng)
        noise = y - x
        np.testing.assert_allclose(10 * np.log10(x.var(1) / (noise ** 2).mean(1)), snr, atol=1e-9)
        np.testing.assert_allclose(ach, snr, atol=1e-9)


def test_zero_power_input_is_explicit():
    x = np.zeros((1, 256))
    y, ach = add_noise_snr(x, 10, np.random.default_rng(0))
    assert np.isnan(ach).all() and np.array_equal(y, x)


def test_disturbances_are_seed_deterministic(rng):
    v, c = _data(rng)
    rows = np.arange(100, 106)
    for sc in build_scenarios(load_config(None)["disturbances"]):
        a1 = apply_scenario(v, c, rows, sc, 7)
        a2 = apply_scenario(v, c, rows, sc, 7)
        for x1, x2 in zip(a1[:3], a2[:3]):
            np.testing.assert_array_equal(x1, x2)
    sc = Scenario("noise_vib_snr0", "noise", "vib", 0.0)
    assert not np.array_equal(apply_scenario(v, c, rows, sc, 7)[0], apply_scenario(v, c, rows, sc, 8)[0])
    # realization depends on the window id, not on batch position (same input for every model/batching)
    sub = apply_scenario(v[2:4], c[2:4], rows[2:4], sc, 7)[0]
    np.testing.assert_array_equal(sub, apply_scenario(v, c, rows, sc, 7)[0][2:4])


def test_targets_and_availability(rng):
    v, c = _data(rng)
    rows = np.arange(6)
    vv, cc, av, _ = apply_scenario(v, c, rows, Scenario("x", "noise", "vib", 0.0), 1)
    assert not np.array_equal(vv, v) and np.array_equal(cc, c) and av.all()
    vv, cc, av, _ = apply_scenario(v, c, rows, Scenario("x", "missing", "cur"), 1)
    assert np.isnan(cc).all() and (av[:, 1] == 0).all() and (av[:, 0] == 1).all() and np.array_equal(vv, v)
    vv, cc, av, _ = apply_scenario(v, c, rows, Scenario("x", "flatline", "both"), 1)
    assert (vv == vv[:, :, :1]).all() and (cc == cc[:, :, :1]).all()
    vv, _, _, _ = apply_scenario(v, c, rows, Scenario("x", "dropout", "vib", 0.25), 1)
    assert ((vv == 0).sum(2) == 256).all()
    vv, _, _, _ = apply_scenario(v, c, rows, Scenario("x", "clip", "vib", 0.5), 1)
    assert np.allclose(np.abs(vv).max(2), 0.5 * np.abs(v).max(2))
    v0 = v.copy()
    apply_scenario(v, c, rows, Scenario("x", "noise", "both", -5.0), 1)
    np.testing.assert_array_equal(v, v0)                  # inputs are never modified in place
