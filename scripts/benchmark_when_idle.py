"""Run the corrected-path resource benchmark only once the machine is idle, into a NEW file.

Idle criterion (fixed in advance, not tuned on results): for `--windows` consecutive windows of
`--window-s` seconds, whole-machine CPU mean < `--max-system-pct` % AND no other process averages
>= `--max-other-pct` % of one logical core. Checked every window; gives up after `--max-hours`
without measuring (unless --run-anyway, in which case the result is labelled as contended).
The benchmark itself also samples contention throughout (`contention_during_measurement`).

usage:
  python scripts/benchmark_when_idle.py --config configs/full.yaml --protocol A --fold 0 --seed 0 \
      --out artifacts/benchmark_corrected/benchmark_full_A_fold0_seed0_idle.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import psutil


def window_load(seconds: float) -> tuple[float, list]:
    me = os.getpid()
    procs = {}
    for p in psutil.process_iter(["name"]):
        try:
            p.cpu_percent(None)
            procs[p.pid] = p
        except psutil.Error:
            pass
    psutil.cpu_percent(None)
    time.sleep(seconds)
    sys_pct = psutil.cpu_percent(None)
    busy = []
    for pid, p in procs.items():
        if pid in (0, me):
            continue
        try:
            v = p.cpu_percent(None)
        except psutil.Error:
            continue
        if v > 0:
            busy.append((v, p.info["name"], pid))
    return sys_pct, sorted(busy, reverse=True)[:5]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--protocol", default="A")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-system-pct", type=float, default=10.0)
    ap.add_argument("--max-other-pct", type=float, default=25.0)
    ap.add_argument("--window-s", type=float, default=30.0)
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--run-anyway", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing: {out} exists (benchmarks are never overwritten)")
    crit = {"max_system_pct": a.max_system_pct, "max_other_process_pct_of_one_core": a.max_other_pct,
            "window_s": a.window_s, "consecutive_windows": a.windows}
    log, ok, t0 = [], 0, time.time()
    while True:
        s, busy = window_load(a.window_s)
        idle = s < a.max_system_pct and all(v < a.max_other_pct for v, _, _ in busy)
        ok = ok + 1 if idle else 0
        log.append({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "system_pct": s, "idle": idle,
                    "top_other": [{"name": n, "pid": pid, "pct_of_one_core": v} for v, n, pid in busy[:3]]})
        print(f"[{log[-1]['t']}] system {s:5.1f}%  idle={idle}  streak={ok}  top: "
              + ", ".join(f"{n}({pid}) {v:.0f}%" for v, n, pid in busy[:3]), flush=True)
        if ok >= a.windows:
            idle_reached = True
            break
        if time.time() - t0 > a.max_hours * 3600:
            idle_reached = False
            if not a.run_anyway:
                print("IDLE NOT REACHED: no measurement taken", flush=True)
                return 3
            break
    from motor_fault.__main__ import main as cli
    print("IDLE REACHED: running benchmark" if idle_reached else "running benchmark WITHOUT idle (contended)", flush=True)
    rc = cli(["benchmark", "--config", a.config, "--protocol", a.protocol, "--fold", str(a.fold),
              "--seed", str(a.seed), "--out", str(out)])
    d = json.loads(out.read_text())
    d["idle_gate"] = {"criterion": crit, "idle_reached_before_measurement": idle_reached,
                      "waited_s": round(time.time() - t0), "pre_measurement_windows": log[-20:]}
    out.write_text(json.dumps(d, indent=2))
    print("BENCHMARK DONE", out, flush=True)
    return rc or 0


if __name__ == "__main__":
    sys.exit(main())
