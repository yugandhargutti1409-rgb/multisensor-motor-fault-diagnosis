"""Serve the motor diagnosis workspace on loopback; no training or external service required."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import tempfile
import threading
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import torch

from ..data.paderborn import DataFormatError, read_recording
from ..inference.bundle import Bundle, InputContractError

STATIC = Path(__file__).with_name("static")
MAX_BODY = 32 * 1024 * 1024
MAX_FILE = 23 * 1024 * 1024


class Workspace:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.lock = threading.Lock()
        self.bundle = Bundle(self.root / "artifacts/runs/full", "A", 0, 0)
        splits = json.loads((self.root / "artifacts/runs/full/splits.json").read_text())
        man = pd.read_csv(self.root / "artifacts/runs/full/data/manifest.csv")
        # Every bundled example is a test bearing for this exact checkpoint bundle.
        mask = (man.bearing_id.isin(splits["folds"][0]["test"]) & man.included & man.readable & man.timing_ok)
        self.samples = {}
        for r in man[mask & (man.rep == 1)].itertuples():
            path = Path(r.source_path)
            path = path if path.is_absolute() else self.root / path
            if path.exists():
                self.samples[r.recording_id] = {"id": r.recording_id, "bearing": r.bearing_id,
                    "condition": r.condition_id, "reference": r.label_name,
                    "speed": int(r.speed_rpm), "path": path}

    def catalog(self):
        return {"samples": [{k: v for k, v in s.items() if k != "path"} for s in self.samples.values()],
                "version": self.bundle.version, "default": "N15_M07_F10_KA09_1"}

    def diagnose(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Please send a diagnosis request object.")
        for key in ("drop_vibration", "drop_current"):
            if type(payload.get(key, False)) is not bool:
                raise ValueError("Sensor switches must be true or false.")
        sample = self.samples.get(payload.get("sample_id"))
        if payload.get("upload") is not None:
            upload = payload["upload"]
            if not isinstance(upload, dict) or not re.fullmatch(r"[A-Za-z0-9_]+\.mat", upload.get("name", "")):
                raise ValueError("Use a Paderborn .mat filename containing letters, digits and underscores.")
            try:
                raw = base64.b64decode(upload.get("base64", ""), validate=True)
            except (ValueError, TypeError) as e:
                raise ValueError("The uploaded file could not be decoded.") from e
            if not raw or len(raw) > MAX_FILE:
                raise ValueError("Choose a nonempty .mat file smaller than 23 MB.")
            with tempfile.TemporaryDirectory(prefix="motor_web_") as d:
                path = Path(d) / upload["name"]
                path.write_bytes(raw)
                rec = read_recording(path)
            reference = None
        elif sample is not None:
            rec = read_recording(sample["path"])
            reference = sample["reference"]
        else:
            raise ValueError("Select one of the available example recordings.")
        with self.lock:
            out = self.bundle.predict_recording(rec.vibration, rec.current, rec.fs,
                drop_vibration=payload.get("drop_vibration", False), drop_current=payload.get("drop_current", False))
        windows = out["windows"]
        probs = [list(w["class_probabilities"].values()) for w in windows if w["class_probabilities"]]
        scores = dict(zip(self.bundle.class_names, np.mean(probs, axis=0).tolist())) if probs else {}
        routes = Counter(w["route"] for w in windows)
        flags = {m: sorted({f for w in windows for f in w["sensor_quality_flags"][m]}) for m in ("vibration", "current")}
        def trace(x):
            # Display-only preview; inference always uses full-resolution recordings.
            n = min(x.shape[-1], int(rec.fs * 0.04))
            idx = np.linspace(0, n - 1, min(n, 240), dtype=int)
            return {"time_ms": (idx / rec.fs * 1000).tolist(), "channels": x[:, idx].tolist()}
        return {"recording": rec.recording_id, "summary": out["summary"], "reference_label": reference,
                "split_role": "held-out test bearing" if reference is not None else "unverified uploaded recording",
                "scores": scores, "routes": dict(routes), "quality_flags": flags, "windows": windows,
                "signals": {"vibration": None if payload.get("drop_vibration") else trace(rec.vibration),
                            "current": None if payload.get("drop_current") else trace(rec.current)},
                "simulated_disturbance": {"vibration_missing": payload.get("drop_vibration", False),
                                          "current_missing": payload.get("drop_current", False)},
                "version": self.bundle.version}


def make_handler(workspace, port):
    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, mime="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def allowed(self):
            hosts = {f"localhost:{self.server.server_port}", f"127.0.0.1:{self.server.server_port}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})

        def do_GET(self):
            if not self.allowed():
                return self.send(403, {"error": "This workspace only accepts local browser requests."})
            path = urlsplit(self.path).path
            if path == "/api/health":
                return self.send(200, {"status": "ready", "service": "motor-fault-workspace"})
            if path == "/api/samples":
                return self.send(200, workspace.catalog())
            files = {"/": ("index.html", "text/html; charset=utf-8"), "/app.css": ("app.css", "text/css"),
                     "/app.js": ("app.js", "text/javascript")}
            if path not in files:
                return self.send(404, {"error": "Page not found."})
            name, mime = files[path]
            return self.send(200, (STATIC / name).read_bytes(), mime)

        def do_POST(self):
            if not self.allowed():
                return self.send(403, {"error": "This workspace only accepts local browser requests."})
            if self.path != "/api/diagnose":
                return self.send(404, {"error": "Endpoint not found."})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_BODY:
                    return self.send(413, {"error": "Choose a recording smaller than 23 MB."})
                payload = json.loads(self.rfile.read(length))
                return self.send(200, workspace.diagnose(payload))
            except (ValueError, TypeError, DataFormatError, InputContractError) as e:
                return self.send(400, {"error": str(e)})
            except Exception:
                import traceback
                traceback.print_exc()
                return self.send(500, {"error": "The recording could not be assessed. Please try a bundled example."})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    torch.set_num_threads(1)
    workspace = Workspace(args.root)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(workspace, args.port))
    print(f"Motor diagnosis ready: http://localhost:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
