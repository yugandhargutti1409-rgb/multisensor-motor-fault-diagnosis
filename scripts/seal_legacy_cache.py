"""Verify historical cached signals against every raw recording and add a provenance sidecar."""
import argparse
from pathlib import Path

from motor_fault.config import load_config
from motor_fault.data.manifest import load_manifest
from motor_fault.preprocessing.cache import seal_legacy_cache


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    man, _ = load_manifest(Path(cfg["output_root"]) / cfg["name"] / "data")
    print(seal_legacy_cache(man, cfg["preprocessing"]))
