"""Benchmark overwrite guard and (when present) provenance checks of the matched-selection ablation."""
import hashlib
import json
from pathlib import Path

import pytest

from motor_fault.__main__ import main

ABL = Path("reports/ablation_matched_selection/ablation_checks.json")
REUSE = Path("artifacts/ablation_matched_selection_freeze/reused_checkpoint_hashes.json")


def test_benchmark_refuses_to_overwrite_existing_output(tmp_path):
    out = tmp_path / "bench.json"
    out.write_text("{}")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        main(["benchmark", "--config", "configs/full.yaml", "--out", str(out)])
    assert out.read_text() == "{}"


@pytest.mark.skipif(not ABL.exists(), reason="ablation not run in this checkout")
def test_ablation_used_matched_three_state_selection_and_reproduced_reused_model():
    c = json.loads(ABL.read_text())
    assert c["fusion_masked_counts_identical_to_original_run"] is True
    assert c["selection"]["n_units"] == 18
    assert c["selection"]["fusion_std_units_with_three_state_objective"] == 18
    assert c["selection"]["fusion_masked_original_rule_states"] == ["both", "vib_only", "cur_only"]


@pytest.mark.skipif(not REUSE.exists(), reason="ablation not seeded in this checkout")
def test_reused_checkpoints_still_byte_identical_to_source():
    d = json.loads(REUSE.read_text())
    src, dst = Path(d["source"]), Path("artifacts/runs/ablation_matched_selection")
    for r in d["files"]:
        h = hashlib.sha256((dst / r["file"]).read_bytes()).hexdigest()
        assert h == r["sha256_source"] == hashlib.sha256((src / r["file"]).read_bytes()).hexdigest(), r["file"]


def test_contention_sampler_records_machine_load():
    import time
    from motor_fault.evaluation.benchmark import ContentionSampler
    with ContentionSampler(interval=0.2) as cs:
        time.sleep(1.5)
    s = cs.summary()
    assert s["n_samples"] >= 2 and 0 <= s["system_cpu_pct_mean"] <= 100
    assert isinstance(s["other_busy_processes"], list)


def test_sampler_discovers_arrivals_without_resetting_existing_counters(monkeypatch):
    from motor_fault.evaluation import _contention_sampler as sampler
    class Process:
        def __init__(self, pid):
            self.pid, self.info, self.calls = pid, {"name": f"p{pid}"}, 0

        def cpu_percent(self, interval):
            self.calls += 1
            return 50.0

    old, new, skipped = Process(10), Process(20), Process(30)
    live = [old]
    monkeypatch.setattr(sampler.psutil, "process_iter", lambda attrs: live)
    records = {}
    sampler.refresh_processes(records, {30})
    records[10][2].append(17.0)
    live.extend([new, skipped])
    sampler.refresh_processes(records, {30})
    assert set(records) == {10, 20}
    assert records[10][2] == [17.0] and old.calls == 1
    assert new.calls == 1 and records[20][2] == []
