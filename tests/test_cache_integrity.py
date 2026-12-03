"""Prevent stale cache reuse after source, exclusion or cached-content changes."""
import numpy as np
import pytest

from motor_fault.config import load_config
from motor_fault.data.manifest import build_manifest, save_manifest, load_manifest, manifest_fingerprint
from motor_fault.data.synthetic import write_synthetic_dataset
from motor_fault.preprocessing.cache import build_cache, cache_key, seal_legacy_cache


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "raw"
    write_synthetic_dataset(root, 1, 1, 0.1, 64000)
    cfg = load_config(None, {"dataset": {"raw_root": str(root)},
                             "preprocessing": {"cache_root": str(tmp_path / "cache")}})
    return build_manifest(cfg, progress=False), cfg["preprocessing"]


def test_v2_manifest_survives_csv_and_detects_exclusion_changes(data, tmp_path):
    man, _ = data
    meta = save_manifest(man, tmp_path / "manifest", "3class")
    loaded, saved = load_manifest(tmp_path / "manifest")
    assert saved["fingerprint_version"] == 2 and manifest_fingerprint(loaded) == meta["fingerprint"]
    loaded.loc[0, "timing_ok"] = False
    assert manifest_fingerprint(loaded) != meta["fingerprint"]
    loaded.to_csv(tmp_path / "manifest/manifest.csv", index=False)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_manifest(tmp_path / "manifest")


def test_cache_key_changes_with_exclusion_metadata(data):
    man, pcfg = data
    altered = man.copy()
    altered.loc[0, "timing_ok"] = False
    assert cache_key(man, pcfg) != cache_key(altered, pcfg)


def test_same_size_raw_file_modification_cannot_reuse_cache(data):
    man, pcfg = data
    build_cache(man, pcfg, progress=False)
    path = man.iloc[0].source_path
    with open(path, "r+b") as f:
        f.seek(30)
        byte = f.read(1)
        f.seek(30)
        f.write(bytes([byte[0] ^ 1]))
    with pytest.raises(RuntimeError, match="source content changed"):
        build_cache(man, pcfg, progress=False)


def test_cache_content_modification_is_detected(data):
    man, pcfg = data
    out = build_cache(man, pcfg, progress=False)
    signals = np.load(out / "signals.npy", mmap_mode="r+")
    signals[0, 0, 0] += 1
    signals.flush()
    del signals
    with pytest.raises(RuntimeError, match="provenance mismatch"):
        build_cache(man, pcfg, progress=False)


def test_legacy_reuse_requires_verified_migration(data):
    man, pcfg = data
    legacy = man.drop(columns=["source_sha256", "readable"])
    out = build_cache(legacy, pcfg, progress=False)
    # Model a pre-sidecar historical cache while retaining its original key and signal bytes.
    original_key = out.name
    original_meta = (out / "meta.json").read_bytes()
    (out / "provenance.json").unlink()
    with pytest.raises(RuntimeError, match="historical cache has no verified provenance"):
        build_cache(legacy, pcfg, progress=False)
    assert seal_legacy_cache(legacy, pcfg) == out
    assert out.name == original_key and (out / "meta.json").read_bytes() == original_meta
    assert build_cache(legacy, pcfg, progress=False) == out
    altered = legacy.copy()
    altered.loc[0, "timing_ok"] = False
    with pytest.raises(RuntimeError, match="provenance mismatch"):
        build_cache(altered, pcfg, progress=False)
