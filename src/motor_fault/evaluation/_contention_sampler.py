"""Separate-process load sampler used by benchmark.ContentionSampler (kept out of the benchmark process
so it cannot compete for the interpreter lock with the code being timed).

usage: python -m motor_fault.evaluation._contention_sampler <out.json> <stop_file> <interval_s> <exclude_pid>
Samples whole-machine CPU % every interval and per-process CPU % (all processes except itself and
<exclude_pid>) every 5th interval, until <stop_file> exists or the excluded (parent) process exits.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import psutil


def refresh_processes(procs, skip):
    """Prime newly discovered processes; keep existing counters and collected samples."""
    for p in psutil.process_iter(["name"]):
        if p.pid in skip or p.pid in procs:
            continue
        try:
            p.cpu_percent(None)
            procs[p.pid] = [p, p.info["name"], []]
        except psutil.Error:
            pass


def main():
    out, stop, interval, parent = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    me = os.getpid()
    skip = {0, me, parent}
    procs = {}

    refresh_processes(procs, skip)
    par = psutil.Process(parent)
    par.cpu_percent(None)
    psutil.cpu_percent(None)
    sys_s, par_s, k = [], [], 0
    while not stop.exists() and psutil.pid_exists(parent):
        time.sleep(interval)
        sys_s.append(psutil.cpu_percent(None))
        try:
            par_s.append(par.cpu_percent(None))
        except psutil.Error:
            break
        k += 1
        if k % 5 == 0:
            for pid, rec in list(procs.items()):
                try:
                    rec[2].append(rec[0].cpu_percent(None))
                except psutil.Error:
                    procs.pop(pid, None)
        # Discover arrivals every interval, allowing a full interval before their first read.
        refresh_processes(procs, skip)
    out.write_text(json.dumps({"system": sys_s, "parent": par_s,
                               "procs": {str(pid): [r[1], r[2]] for pid, r in procs.items() if r[2]}}))


if __name__ == "__main__":
    main()
