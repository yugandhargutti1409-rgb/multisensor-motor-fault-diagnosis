"""Paderborn KAt bearing dataset ingestion.

Verified facts (see docs/data_audit.md for sources):
* Each bearing archive <CODE>.rar extracts to <CODE>/ containing <CODE>.pdf (damage fact sheet),
  optionally measuring_log_<CODE>.pdf, and 80 MATLAB files <COND>_<CODE>_<rep>.mat
  (4 operating settings x 20 repetitions).
* Each .mat holds one struct named like the file stem with fields Info, X, Y, Description.
  X holds the time axes (rasters Mech_4kHz, HostService, Temp_1Hz); Y holds the channels
  (force, phase_current_1, phase_current_2, speed, temp_2_bearing_module, torque, vibration_1),
  each with an XIndex pointing into X.
* vibration_1, phase_current_1 and phase_current_2 share the HostService raster (64 kHz per the
  measuring log), i.e. they are sampled on one common time axis -> sample-synchronous.

Labels are read from the fact-sheet PDFs ("Component" = OR / IR, "Mode", "Damage method",
"Extent of damage"), never inferred from the file or bearing names.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CONDITIONS = {
    # Documented on the KAt-DataCenter "operating conditions" page and in the measuring logs.
    "N15_M07_F10": {"speed_rpm": 1500, "torque_nm": 0.7, "radial_force_n": 1000},
    "N09_M07_F10": {"speed_rpm": 900, "torque_nm": 0.7, "radial_force_n": 1000},
    "N15_M01_F10": {"speed_rpm": 1500, "torque_nm": 0.1, "radial_force_n": 1000},
    "N15_M07_F04": {"speed_rpm": 1500, "torque_nm": 0.7, "radial_force_n": 400},
}
VIB_CHANNELS = ("vibration_1",)
CUR_CHANNELS = ("phase_current_1", "phase_current_2")
EXPECTED_FS = 64000.0
FS_TOLERANCE = 0.03
FILE_RE = re.compile(r"^(N\d\d_M\d\d_F\d\d)_([A-Z]{1,2}\d{2,3})_(\d+)$")


class DataFormatError(RuntimeError):
    """Raised with an actionable message when raw files do not match the documented layout."""


# --------------------------------------------------------------------------- fact sheets
@dataclass
class FactSheet:
    bearing_id: str
    has_damage_section: bool
    components: list[str] = field(default_factory=list)  # e.g. ["OR"], ["IR"], ["OR", "IR"]
    mode: str | None = None          # e.g. "artificial", "fatigue: pitting" (raw text)
    damage_method: str | None = None
    extent: str | None = None
    n_damages: int | None = None
    combination: str | None = None
    raw_text: str = ""
    anomalies: list[str] = field(default_factory=list)

    @property
    def damage_origin(self) -> str:
        if not self.has_damage_section:
            return "none"
        return "artificial" if (self.mode or "").lower().startswith("artificial") else "real"

    @property
    def location(self) -> str:
        """healthy | outer_ring | inner_ring | combined  (from the Component row only)."""
        if not self.has_damage_section:
            return "healthy"
        comps = set(self.components)
        if comps == {"OR"}:
            return "outer_ring"
        if comps == {"IR"}:
            return "inner_ring"
        if comps == {"OR", "IR"}:
            return "combined"
        raise DataFormatError(
            f"Fact sheet for {self.bearing_id}: could not determine damage component from "
            f"Component row {self.components!r}. Inspect the PDF manually.")


def _row(text: str, label: str) -> str | None:
    m = re.search(rf"^\s*{label}\s*(.*)$", text, flags=re.MULTILINE)
    return m.group(1).strip() if m else None


def parse_factsheet_text(bearing_id: str, text: str) -> FactSheet:
    has_damage = re.search(r"Number of damages", text) is not None
    fs = FactSheet(bearing_id=bearing_id, has_damage_section=has_damage, raw_text=text)
    if not has_damage:
        return fs
    nd = _row(text, "Number of damages")
    if nd:
        m = re.match(r"(\d+)", nd)
        fs.n_damages = int(m.group(1)) if m else None
    comp = _row(text, "Component")
    raw = re.findall(r"\b(OR|IR|AR)\b", comp or "")
    if "AR" in raw:
        # Documented alias: at least one fact sheet (KA08) writes "AR" (German "Aussenring" =
        # outer ring) although its own legend defines only OR/IR. Recorded as an anomaly.
        fs.anomalies.append("Component row uses 'AR' (German Aussenring); mapped to OR")
    fs.components = ["OR" if c == "AR" else c for c in raw]
    fs.mode = _row(text, "Mode")
    fs.damage_method = _row(text, r"Damage occurrence\s*Damage method") or _row(text, "Damage method")
    fs.extent = _row(text, "Extent of damage")
    fs.combination = _row(text, "Damage combination")
    return fs


def parse_factsheet_pdf(pdf_path: Path) -> FactSheet:
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover
        raise DataFormatError("pypdf is required to read Paderborn fact sheets: pip install pypdf") from e
    reader = PdfReader(str(pdf_path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    m = re.search(r"Profile of rolling bearing damage \(Bearing: (\w+)\)", text)
    code = pdf_path.stem
    if m and m.group(1) != code:
        raise DataFormatError(f"{pdf_path}: fact sheet names bearing {m.group(1)}, file is {code}")
    return parse_factsheet_text(code, text)


# --------------------------------------------------------------------------- recordings
@dataclass
class Recording:
    recording_id: str
    vibration: np.ndarray   # (1, N) float64
    current: np.ndarray     # (2, N) float64
    fs: float               # documented nominal rate (64 kHz)
    time: np.ndarray        # (N,) shared time axis (host timestamps)
    fs_timestamps: float = float("nan")  # (N-1)/(t_end-t_0), audit only

    @property
    def short_step_fraction(self) -> float:
        """Fraction of timestamp steps shorter than half the nominal period (burst artifacts)."""
        return float(np.mean(np.diff(self.time) < 0.5 / EXPECTED_FS))

    @property
    def timing_ok(self) -> bool:
        return abs(self.fs_timestamps - EXPECTED_FS) / EXPECTED_FS <= FS_TOLERANCE


def _struct_from_mat(path: Path):
    import scipy.io as sio

    try:
        m = sio.loadmat(str(path))
    except Exception as e:  # noqa: BLE001
        raise DataFormatError(f"{path}: cannot be read as a MATLAB file ({e}). Re-extract the archive.") from e
    keys = [k for k in m if not k.startswith("__")]
    if len(keys) != 1:
        raise DataFormatError(f"{path}: expected exactly one top-level struct, found {keys}")
    s = m[keys[0]]
    if s.dtype.names is None or not {"X", "Y"} <= set(s.dtype.names):
        raise DataFormatError(f"{path}: top-level struct lacks X/Y fields (fields={s.dtype.names})")
    return keys[0], s[0, 0]


def read_recording(path: str | Path, strict_rate: bool = True) -> Recording:
    """Read vibration_1 and both phase currents with the shared time axis, verifying synchrony."""
    path = Path(path)
    key, s = _struct_from_mat(path)
    if key != path.stem:
        raise DataFormatError(f"{path}: struct name {key!r} does not match file stem")
    X, Y = s["X"], s["Y"]
    chans = {}
    for i in range(Y.shape[1]):
        e = Y[0, i]
        name = str(np.asarray(e["Name"]).squeeze())
        xi = int(np.asarray(e["XIndex"]).squeeze())
        chans[name] = (np.asarray(e["Data"], dtype=np.float64).ravel(), xi)
    needed = VIB_CHANNELS + CUR_CHANNELS
    missing = [c for c in needed if c not in chans]
    if missing:
        raise DataFormatError(f"{path}: missing channels {missing}; available {sorted(chans)}")
    xidx = {chans[c][1] for c in needed}
    if len(xidx) != 1:
        raise DataFormatError(f"{path}: vibration/current channels use different time axes {xidx}; "
                              "synchronous alignment cannot be assumed")
    xi = xidx.pop()
    t = np.asarray(X[0, xi - 1]["Data"], dtype=np.float64).ravel()  # MATLAB 1-based XIndex
    lens = {c: chans[c][0].size for c in needed}
    if len(set(lens.values())) != 1 or t.size != next(iter(lens.values())):
        raise DataFormatError(f"{path}: channel/time-axis length mismatch {lens}, time={t.size}")
    # The HostService time vector holds host-clock timestamps quantized to ~0.43 us ticks
    # (consecutive steps alternate e.g. 15.398 / 15.826 us, with occasional short steps), and some
    # files contain slightly more than 4 s * 64 kHz samples over a 4.0 s time span. We therefore use
    # the DOCUMENTED acquisition rate (measuring log: 64 kHz) as the sampling rate and record the
    # timestamp-derived mean rate for audit. Files whose mean rate deviates by more than
    # FS_TOLERANCE are rejected.
    span = float(t[-1] - t[0])
    if span <= 0 or np.any(np.diff(t) <= 0):
        raise DataFormatError(f"{path}: time axis is not strictly increasing")
    fs_ts = (t.size - 1) / span
    if strict_rate and abs(fs_ts - EXPECTED_FS) / EXPECTED_FS > FS_TOLERANCE:
        raise DataFormatError(f"{path}: sampling rate {fs_ts:.1f} Hz (from timestamps) differs from "
                              f"documented 64 kHz by more than {FS_TOLERANCE:.0%}")
    fs = EXPECTED_FS
    vib = np.stack([chans[c][0] for c in VIB_CHANNELS])
    cur = np.stack([chans[c][0] for c in CUR_CHANNELS])
    return Recording(recording_id=path.stem, vibration=vib, current=cur, fs=fs, time=t, fs_timestamps=fs_ts)


def parse_filename(stem: str) -> tuple[str, str, int]:
    m = FILE_RE.match(stem)
    if not m:
        raise DataFormatError(f"Unexpected file name {stem!r}; expected <COND>_<BEARING>_<rep>.mat")
    cond, bearing, rep = m.group(1), m.group(2), int(m.group(3))
    if cond not in CONDITIONS:
        raise DataFormatError(f"{stem}: undocumented operating condition {cond}")
    return cond, bearing, rep


ACQUISITION_HELP = """
Paderborn data not found or incomplete under {root}.
Acquire it (CC BY-NC 4.0; cite Lessmeier et al. 2016) with:
    python scripts/download_paderborn.py --bearings all
which downloads https://groups.uni-paderborn.de/kat/BearingDataCenter/<CODE>.rar
(32 archives, ~5.1 GB) into data/raw/paderborn/archives/ and extracts them with a
libarchive-capable `tar` (Windows 10+/11 built-in tar.exe, or bsdtar) into {root}.
"""
