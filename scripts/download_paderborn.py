"""Download and extract the Paderborn KAt bearing archives (CC BY-NC 4.0; cite Lessmeier et al. 2016).

    python scripts/download_paderborn.py --bearings all
    python scripts/download_paderborn.py --bearings K001,KA01,KI01

Archives come from the official directory https://groups.uni-paderborn.de/kat/BearingDataCenter/
(32 x ~150-180 MB, ~5.1 GB total; ~20 GB extracted). Extraction needs a libarchive-based `tar`
that reads RAR (Windows 10/11 built-in tar.exe, or bsdtar on Linux/macOS); otherwise extract
manually with unrar/7-Zip into data/raw/paderborn/extracted/<CODE>/.
Raw archives and extracted files are treated as immutable inputs.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

BASE = "https://groups.uni-paderborn.de/kat/BearingDataCenter/"
ALL = ["K001", "K002", "K003", "K004", "K005", "K006",
       "KA01", "KA03", "KA04", "KA05", "KA06", "KA07", "KA08", "KA09", "KA15", "KA16", "KA22", "KA30",
       "KB23", "KB24", "KB27",
       "KI01", "KI03", "KI04", "KI05", "KI07", "KI08", "KI14", "KI16", "KI17", "KI18", "KI21"]


def tar_exe() -> str:
    win = Path(r"C:\Windows\System32\tar.exe")
    if win.exists():
        return str(win)
    for name in ("bsdtar", "tar"):
        p = shutil.which(name)
        if p:
            return p
    sys.exit("no tar found; extract the .rar archives manually")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bearings", default="all")
    ap.add_argument("--root", default="data/raw/paderborn")
    a = ap.parse_args()
    codes = ALL if a.bearings == "all" else a.bearings.split(",")
    unknown = set(codes) - set(ALL)
    if unknown:
        sys.exit(f"unknown bearing codes {sorted(unknown)}")
    root = Path(a.root)
    arch, ext = root / "archives", root / "extracted"
    arch.mkdir(parents=True, exist_ok=True)
    ext.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free / 1e9
    print(f"free disk: {free:.1f} GB (need ~{0.8 * len(codes):.1f} GB for {len(codes)} bearings incl. extraction)")
    for c in codes:
        dst = arch / f"{c}.rar"
        if not dst.exists():
            print(f"downloading {c} ...", flush=True)
            tmp = dst.with_suffix(".part")
            urllib.request.urlretrieve(BASE + f"{c}.rar", tmp)
            tmp.replace(dst)
        if not (ext / c / f"{c}.pdf").exists():
            subprocess.run([tar_exe(), "-xf", str(dst.resolve())], cwd=ext, check=True)
            print(f"extracted {c}")


if __name__ == "__main__":
    main()
