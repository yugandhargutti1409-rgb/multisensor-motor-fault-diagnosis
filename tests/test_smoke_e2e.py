"""End-to-end SYNTHETIC smoke execution through the CLI (pipeline integration only)."""
import json

import pandas as pd
import yaml

from motor_fault.__main__ import main


def test_cli_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = {"name": "t", "dataset": {"kind": "synthetic", "raw_root": "raw",
                                   "synthetic": {"n_bearings_per_class": 3, "n_recordings": 1, "duration_s": 0.5, "fs": 64000}},
           "preprocessing": {"window_s": 0.064, "max_train_windows_per_recording": 3, "cache_root": "cache"},
           "splits": {"n_outer_folds": 3, "val_bearings_per_class": {"healthy": 1, "outer_ring": 1, "inner_ring": 1}},
           "feature_model": {"n_estimators": 10, "grid": [{"max_depth": 4, "max_features": "sqrt"}]},
           "neural": {"max_epochs": 1, "patience": 1, "seeds": [0], "threads": 2, "batch_size": 32},
           "disturbances": {"snr_db": [0], "clip_levels": [0.5]},
           "protocols": ["A", "B"], "output_root": "out", "benchmark": {"warmup": 1, "iters": 3, "threads": 1}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    for cmd in ("audit-data", "prepare", "train", "calibrate", "evaluate", "benchmark", "report"):
        main([cmd, "--config", "c.yaml"])
    run = tmp_path / "out" / "t"
    sizes = json.loads((run / "protocol_A" / "fold_0" / "subset_sizes.json").read_text())
    std = json.loads((run / "protocol_A" / "fold_0" / "standardizer.json").read_text())
    assert std["n_fit"] == sizes["train"]                       # normalization fit on training windows only
    counts = pd.read_csv(run / "protocol_A" / "fold_0" / "seed_0" / "counts.csv.gz")
    per = counts.groupby(["model", "scenario"])["count"].sum()
    assert per.nunique() == 1 and per.iloc[0] == sizes["test"]  # identical test windows for every model/scenario
    assert (counts[(counts.scenario == "both_missing") & (counts.model == "sys_full")]["pred"] == -1).all()
    assert (tmp_path / "reports" / "t" / "results.md").exists()
    main(["predict", "--config", "c.yaml", "--mat", "raw/SA01/N15_M07_F10_SA01_1.mat", "--drop-vibration"])
