"""Start the local browser workspace without using an existing PowerShell window."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
URL = "http://localhost:8501"


def ready():
    try:
        with urlopen(URL + "/api/health", timeout=1) as r:
            return json.load(r).get("service") == "motor-fault-workspace"
    except Exception:
        return False


if __name__ == "__main__":
    if not ready():
        logs = ROOT / "artifacts/web"
        logs.mkdir(parents=True, exist_ok=True)
        python = Path(sys.executable)
        if python.name.lower() == "pythonw.exe":
            python = python.with_name("python.exe")
        with open(logs / "server.log", "ab") as out, open(logs / "server.err.log", "ab") as err:
            proc = subprocess.Popen([str(python), "-m", "motor_fault.web", "--root", str(ROOT)], cwd=ROOT,
                                    stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        (logs / "server.pid").write_text(str(proc.pid))
        for _ in range(60):
            if ready():
                break
            if proc.poll() is not None:
                raise SystemExit(f"Browser service stopped. See {logs / 'server.err.log'}")
            time.sleep(0.5)
        else:
            raise SystemExit(f"Service is still starting. See {logs / 'server.err.log'}")
    webbrowser.open(URL)
