import numpy as np
import pytest

from motor_fault.preprocessing.normalize import ChannelStandardizer
from motor_fault.preprocessing.signal import decimate, window_starts


def test_standardizer_uses_only_training_statistics(rng):
    train = rng.normal(5.0, 2.0, size=(50, 3, 256))
    test = rng.normal(-100.0, 30.0, size=(50, 3, 256))
    s = ChannelStandardizer().fit(train)
    np.testing.assert_allclose(s.mean, train.mean(axis=(0, 2)))
    np.testing.assert_allclose(s.std, train.std(axis=(0, 2)))
    z = s.transform(test)
    assert z.mean() < -40          # test distribution is NOT re-centred -> no test-statistics leakage
    with pytest.raises(ValueError):
        ChannelStandardizer().fit(np.full((2, 3, 8), np.nan))


def test_paired_alignment_survives_decimation_and_windowing():
    fs, q, n = 64000, 4, 64000
    vib, cur = np.zeros(n), np.zeros((2, n))
    events = [10000, 30000, 50001]
    for e in events:                       # one physical event seen by both sensors at the same sample
        vib[e] = 1.0
        cur[:, e] = 1.0
    y = decimate(np.vstack([vib, cur]), q)
    win = 2048
    for s in window_starts(y.shape[1], win, win):
        seg = y[:, s:s + win]
        if np.abs(seg[0]).max() > 0.1:
            pv = np.argmax(np.abs(seg[0]))
            assert np.argmax(np.abs(seg[1])) == pv and np.argmax(np.abs(seg[2])) == pv
    peaks = [np.argmax(np.abs(y[0, int(e / q) - 50: int(e / q) + 50])) + int(e / q) - 50 for e in events]
    assert all(abs(p - e / q) <= 1 for p, e in zip(peaks, events))   # filter delay compensated


def test_windows_never_cross_recording_boundary():
    for n, win, hop in [(1000, 256, 256), (1000, 256, 128), (255, 256, 256), (1024, 256, 256)]:
        st = window_starts(n, win, hop)
        assert all(s + win <= n for s in st)
        assert len(st) == (0 if n < win else (n - win) // hop + 1)


def test_decimation_rejects_missing_samples():
    x = np.ones((1, 100))
    x[0, 5] = np.nan
    with pytest.raises(ValueError):
        decimate(x, 4)
