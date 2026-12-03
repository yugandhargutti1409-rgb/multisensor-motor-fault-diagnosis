"""Hosted inference with small ONNX models; the research training pipeline stays local."""
import base64
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from motor_fault.data.paderborn import read_recording, DataFormatError
from motor_fault.inference.bundle import Bundle, summarize_recording, InputContractError

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
MAX_BODY = 4 * 1024 * 1024
MAX_FILE = int(2.9 * 1024 * 1024)


@lru_cache(maxsize=1)
def examples():
    return {s["id"]: s for s in json.loads((ASSETS / "samples.json").read_text())}


@lru_cache(maxsize=1)
def bundle():
    return Bundle()


def catalog():
    return {"samples": [{k: v for k, v in s.items() if k != "signals"} for s in examples().values()],
            "version": json.loads((ASSETS / "bundle.json").read_text())["version"],
            "default": "N15_M07_F10_KA09_1"}


def diagnose(payload):
    if not isinstance(payload, dict):
        raise ValueError("Please send a diagnosis request object.")
    dv, dc = payload.get("drop_vibration", False), payload.get("drop_current", False)
    if type(dv) is not bool or type(dc) is not bool:
        raise ValueError("Sensor switches must be true or false.")
    model = bundle()
    reference = None
    if payload.get("upload") is not None:
        upload = payload["upload"]
        if not isinstance(upload, dict) or not re.fullmatch(r"[A-Za-z0-9_]+\.mat", upload.get("name", "")):
            raise ValueError("Choose a Paderborn-format .mat recording with its original filename.")
        raw = base64.b64decode(upload.get("base64", ""), validate=True)
        if not raw or len(raw) > MAX_FILE:
            raise ValueError("Hosted uploads must be smaller than 2.9 MB. Use the examples or the local app for larger recordings.")
        with tempfile.TemporaryDirectory(prefix="motor_upload_") as d:
            path = Path(d) / upload["name"]
            path.write_bytes(raw)
            rec = read_recording(path)
        out = model.predict_recording(rec.vibration, rec.current, rec.fs, drop_vibration=dv, drop_current=dc)
        sid = rec.recording_id
        def trace(x):
            n = min(x.shape[-1], int(rec.fs * 0.04))
            idx = np.linspace(0, n - 1, min(n, 240), dtype=int)
            return {"time_ms": (idx / rec.fs * 1000).tolist(), "channels": x[:, idx].tolist()}
        signals = {"vibration": trace(rec.vibration), "current": trace(rec.current)}
    else:
        sample = examples().get(payload.get("sample_id"))
        if sample is None:
            raise ValueError("Select one of the bundled held-out recordings.")
        sid, reference, signals = sample["id"], sample["reference"], sample["signals"]
        with np.load(ASSETS / f"{sid}.npz", allow_pickle=False) as arrays:
            v, c = arrays["vibration"], arrays["current"]
        results = model.predict_windows(None if dv else v, None if dc else c, n_requests=len(v))
        out = {"windows": results, "summary": summarize_recording(results)}
    windows = out["windows"]
    scores = [list(w["class_probabilities"].values()) for w in windows if w["class_probabilities"]]
    return {"recording": sid, "summary": out["summary"], "reference_label": reference,
            "split_role": "held-out test bearing" if reference is not None else "unverified uploaded recording",
            "scores": dict(zip(model.class_names, np.mean(scores, axis=0).tolist())) if scores else {},
            "routes": dict(Counter(w["route"] for w in windows)), "windows": windows,
            "quality_flags": {m: sorted({f for w in windows for f in w["sensor_quality_flags"][m]}) for m in ("vibration", "current")},
            "signals": {"vibration": None if dv else signals["vibration"], "current": None if dc else signals["current"]},
            "simulated_disturbance": {"vibration_missing": dv, "current_missing": dc}, "version": model.version}


def send(request, code, payload):
    raw = json.dumps(payload, allow_nan=False).encode()
    request.send_response(code)
    request.send_header("Content-Type", "application/json")
    request.send_header("Content-Length", str(len(raw)))
    request.send_header("Cache-Control", "no-store")
    request.send_header("X-Content-Type-Options", "nosniff")
    request.end_headers()
    request.wfile.write(raw)
