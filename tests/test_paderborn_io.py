import numpy as np
import pytest
import scipy.io as sio

from motor_fault.data import paderborn as pb
from motor_fault.data.synthetic import _paderborn_struct, write_synthetic_dataset

# Field layout of the real KA01 fact-sheet text as extracted with pypdf (abbreviated).
KA01_TEXT = """Profile of rolling bearing damage (Bearing: KA01)
Number of damages 1
Mode   artificial
Component  OR
Damage combination S
Extent of damage 1
Damage occurrence Damage method EDM machining
"""


def test_factsheet_parsing():
    fs = pb.parse_factsheet_text("KA01", KA01_TEXT)
    assert fs.location == "outer_ring" and fs.damage_origin == "artificial" and fs.extent == "1"
    assert fs.damage_method == "EDM machining"
    assert pb.parse_factsheet_text("K001", "Profile without damage table").location == "healthy"
    comb = pb.parse_factsheet_text("KB99", KA01_TEXT.replace("Component  OR", "Component  IR OR"))
    assert comb.location == "combined"
    bad = pb.parse_factsheet_text("KX01", KA01_TEXT.replace("Component  OR", "Component  ??"))
    with pytest.raises(pb.DataFormatError):
        _ = bad.location


def test_read_recording_roundtrip_and_synchrony(tmp_path):
    n = 6400
    v, c1, c2 = np.arange(n) * 1.0, np.arange(n) * 2.0, np.arange(n) * 3.0
    stem = "N15_M07_F10_KA01_1"
    sio.savemat(tmp_path / f"{stem}.mat", {stem: _paderborn_struct(v, c1, c2, 64000.0)})
    r = pb.read_recording(tmp_path / f"{stem}.mat")
    assert r.fs == pytest.approx(64000.0)
    np.testing.assert_array_equal(r.vibration[0], v)
    np.testing.assert_array_equal(r.current, np.vstack([c1, c2]))


def test_reader_rejects_wrong_rate_and_bad_names(tmp_path):
    stem = "N15_M07_F10_KA01_2"
    sio.savemat(tmp_path / f"{stem}.mat", {stem: _paderborn_struct(np.ones(800), np.ones(800), np.ones(800), 8000.0)})
    with pytest.raises(pb.DataFormatError, match="sampling rate"):
        pb.read_recording(tmp_path / f"{stem}.mat")
    with pytest.raises(pb.DataFormatError):
        pb.parse_filename("N99_M07_F10_KA01_1")


def test_synthetic_fixture_is_deterministic(tmp_path):
    a = write_synthetic_dataset(tmp_path / "a", 1, 1, 0.05)
    b = write_synthetic_dataset(tmp_path / "b", 1, 1, 0.05)
    ra = pb.read_recording(a / "SA01" / "N15_M07_F10_SA01_1.mat")
    rb = pb.read_recording(b / "SA01" / "N15_M07_F10_SA01_1.mat")
    np.testing.assert_array_equal(ra.vibration, rb.vibration)
