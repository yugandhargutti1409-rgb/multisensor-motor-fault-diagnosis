#!/usr/bin/env bash
# Compact progress of a run: finished (protocol, fold, seed) units and the latest log lines.
run=${1:-artifacts/runs/full}
for p in A B; do echo "protocol $p done units: $(ls $run/protocol_$p/fold_*/seed_*/done.json 2>/dev/null | wc -l)/18"; done
for f in artifacts/full_A.out artifacts/full_B.out; do grep -vE " ep[0-9]" $f 2>/dev/null | tail -1 | cut -c1-110; grep -E "Traceback|Error" $f | tail -2; done
