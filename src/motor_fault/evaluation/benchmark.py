"""Resource measurement.

Definitions:
  trainable parameters   sum of numel of requires_grad parameters
  serialized size        bytes of torch.save(state_dict) on disk (checkpoint file includes metadata)
  model latency          wall time of one forward pass, batch size 1, torch.no_grad, after warmup
  end-to-end latency     raw 64 kHz window (vib 1 ch + cur 2 ch) -> anti-aliased decimation ->
                         quality checks -> normalization -> routing -> calibrated decision
  process RSS            psutil resident set size of this process (OS view, includes interpreter,
                         libraries and allocator caches)
  RSS delta              RSS after loading a component minus RSS before (approximate; allocator reuse)
  peak RSS               OS peak working set (Windows: peak_wset; Linux: ru_maxrss) of the process
No GPU was used in this project (none available); GPU timing would require torch.cuda.synchronize().
"""
from __future__ import annotations

import gc
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from ..training.neural import load_checkpoint, serialized_size, state_avail
from ..models.cnn import n_params
from .metrics import INSPECT  # noqa: F401


def _rss() -> int:
    return psutil.Process(os.getpid()).memory_info().rss


def _peak() -> int | None:
    mi = psutil.Process(os.getpid()).memory_info()
    return getattr(mi, "peak_wset", None)


def _timeit(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1e3
    return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)),
            "p99_ms": float(np.percentile(ts, 99)), "mean_ms": float(ts.mean()), "n": int(iters)}


def environment() -> dict:
    import scipy
    import sklearn
    return {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "cpu_count_logical": psutil.cpu_count(), "cpu_count_physical": psutil.cpu_count(logical=False),
            "cuda_available": torch.cuda.is_available(), "device": "cpu", "torch_threads": torch.get_num_threads()}


class ContentionSampler:
    """Samples machine load in a SEPARATE process (`_contention_sampler`) while the benchmark runs, so
    every result carries the contention it was measured under without the sampler competing for this
    process's interpreter lock. System CPU % is psutil's whole-machine figure (it includes this
    benchmark's own thread and the sampler); 'other processes' are those other than the benchmark and
    the sampler averaging >= `min_pct` % of one logical core (names and pids only)."""

    def __init__(self, interval=0.5, min_pct=5.0):
        self.interval, self.min_pct = interval, min_pct
        self.data = {"system": [], "parent": [], "procs": {}}

    def __enter__(self):
        import subprocess
        import sys
        import tempfile
        import time as _t
        self._dir = Path(tempfile.mkdtemp(prefix="mf_contention_"))
        self._out, self._stop = self._dir / "samples.json", self._dir / "stop"
        self._p = subprocess.Popen([sys.executable, "-m", "motor_fault.evaluation._contention_sampler",
                                    str(self._out), str(self._stop), str(self.interval), str(os.getpid())])
        _t.sleep(max(2.0, 4 * self.interval))  # sampler primes its counters before the timed work starts
        return self

    def __exit__(self, *exc):
        import shutil
        self._stop.write_text("stop")
        try:
            self._p.wait(timeout=60)
        except Exception:
            self._p.kill()
        if self._out.exists():
            self.data = json.loads(self._out.read_text())
        shutil.rmtree(self._dir, ignore_errors=True)

    def summary(self) -> dict:
        s = np.array(self.data["system"], float) if self.data["system"] else np.array([np.nan])
        busy = sorted(({"name": n, "pid": int(pid), "mean_pct_of_one_core": float(np.mean(v)),
                        "max_pct_of_one_core": float(np.max(v))}
                       for pid, (n, v) in self.data["procs"].items() if v and np.mean(v) >= self.min_pct),
                      key=lambda d: -d["mean_pct_of_one_core"])
        own = self.data["parent"]
        return {"sampler": "separate process", "n_samples": len(self.data["system"]), "interval_s": self.interval,
                "system_cpu_pct_mean": float(np.nanmean(s)), "system_cpu_pct_median": float(np.nanmedian(s)),
                "system_cpu_pct_max": float(np.nanmax(s)),
                "benchmark_process_pct_of_one_core_mean": float(np.mean(own)) if own else None,
                "logical_cpus": psutil.cpu_count(), "other_busy_processes": busy}


def run_benchmark(run_dir: Path, cfg: dict, protocol="A", fold=0, seed=0, out_path: Path | None = None) -> dict:
    with ContentionSampler() as cs:
        res = _run_benchmark(run_dir, cfg, protocol, fold, seed)
    res["contention_during_measurement"] = cs.summary()
    if out_path:
        Path(out_path).write_text(json.dumps(res, indent=2))
    return res


def _run_benchmark(run_dir: Path, cfg: dict, protocol="A", fold=0, seed=0) -> dict:
    from ..inference.bundle import Bundle, MODEL_FILES

    b = cfg["benchmark"]
    torch.set_num_threads(int(b["threads"]))
    sd = Path(run_dir) / f"protocol_{protocol}" / f"fold_{fold}" / f"seed_{seed}"
    p = cfg["preprocessing"]
    L = int(round(p["target_fs"] * p["window_s"]))
    res = {"environment": environment(), "input": {"vib_shape": [1, 1, L], "cur_shape": [1, 2, L],
                                                    "raw_fs": 64000, "target_fs": p["target_fs"]},
           "warmup": b["warmup"], "iters": b["iters"], "models": {}}
    rng = np.random.default_rng(0)
    v = torch.from_numpy(rng.standard_normal((1, 1, L)).astype(np.float32))
    c = torch.from_numpy(rng.standard_normal((1, 2, L)).astype(np.float32))
    a = torch.from_numpy(state_avail(1, "both"))
    gc.collect()
    for m in MODEL_FILES:
        ck = sd / f"{m}.pt"
        r0 = _rss()
        model, _ = load_checkpoint(ck)
        r1 = _rss()
        with torch.no_grad():
            lat = _timeit(lambda: model(v, c, a), b["warmup"], b["iters"])
        res["models"][m] = {"trainable_params": n_params(model), "state_dict_bytes": serialized_size(model),
                            "checkpoint_file_bytes": ck.stat().st_size, "rss_delta_load_bytes": r1 - r0,
                            "latency_batch1": lat}
        del model
        gc.collect()
    rf = Path(run_dir) / f"protocol_{protocol}" / f"fold_{fold}" / "rf_models.pkl"
    if rf.exists():
        res["rf_models_pickle_bytes"] = rf.stat().st_size
    r0 = _rss()
    bundle = Bundle(run_dir, protocol, fold, seed)
    r1 = _rss()
    # shortest raw input that yields exactly one window after decimation and the 10 ms edge trims
    n64 = bundle.min_raw_samples(64000.0)
    vib64 = rng.standard_normal((1, n64))
    cur64 = rng.standard_normal((2, n64))

    def e2e():
        wv, wc = bundle.windows_from_raw(vib64, cur64, 64000.0)
        return bundle.predict_windows(wv[:1], wc[:1])

    def e2e_fallback():
        wv, wc = bundle.windows_from_raw(vib64, cur64, 64000.0)
        return bundle.predict_windows(wv[:1], None)

    def executed(fn):
        # the route the policy actually took for the timed input (identical on every iteration: fixed input)
        r = fn()[0]
        return {k: r[k] for k in ("route", "usable_state", "status", "reason", "sensor_availability", "sensor_quality_flags")}

    res["bundle"] = {"models_resident": sorted(bundle.models), "files_bytes": int(sum(f.stat().st_size for f in bundle.files())),
                     "rss_delta_load_bytes": r1 - r0, "process_rss_bytes": _rss(),
                     "policy_routes": dict(bundle.policy.routes),
                     "raw_input_samples_per_channel": int(n64),
                     "executed_both_sensors": executed(e2e),
                     "executed_vibration_only": executed(e2e_fallback),
                     "end_to_end_both_sensors": _timeit(e2e, b["warmup"], b["iters"]),
                     "end_to_end_vibration_only": _timeit(e2e_fallback, b["warmup"], b["iters"])}
    res["process_peak_rss_bytes"] = _peak()
    res["memory_note"] = ("RSS = OS resident set of the whole Python process; deltas are approximate. "
                          "No framework-level peak allocator statistic is available for PyTorch CPU tensors; "
                          "model file sizes are reported separately and are not memory measurements.")
    return res
