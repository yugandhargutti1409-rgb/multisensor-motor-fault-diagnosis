"""Local web API exercises saved models without training or sending data off the machine."""
from http.server import ThreadingHTTPServer
import base64
import json
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import torch

from motor_fault.web.__main__ import Workspace, make_handler


@pytest.fixture(scope="module")
def workspace():
    if not Path("artifacts/runs/full/splits.json").exists():
        pytest.skip("real trained study bundle is not distributed with the source checkout")
    torch.set_num_threads(1)
    return Workspace(Path.cwd())


@pytest.mark.parametrize("vib,cur", [(False, False), (True, False), (False, True), (True, True)])
def test_real_web_diagnosis_all_availability_states(workspace, vib, cur):
    r = workspace.diagnose({"sample_id": "N15_M07_F10_KA09_1", "drop_vibration": vib, "drop_current": cur})
    assert r["split_role"] == "held-out test bearing"
    assert r["summary"]["n_windows"] == len(r["windows"]) > 0
    assert (r["signals"]["vibration"] is None) == vib
    assert (r["signals"]["current"] is None) == cur
    if vib and cur:
        assert r["summary"]["n_accepted"] == 0 and not r["scores"]
        assert all(w["reason"] == "no_usable_sensor" for w in r["windows"])


def test_samples_exclude_training_bearings(workspace):
    catalog = workspace.catalog()
    assert catalog["samples"] and all("path" not in s for s in catalog["samples"])
    assert all(s["bearing"] in {"K004", "KA07", "KA09", "KI07", "KI18"} for s in catalog["samples"])


def test_bad_requests_cannot_select_arbitrary_files(workspace):
    with pytest.raises(ValueError):
        workspace.diagnose({"sample_id": "../../secrets"})
    with pytest.raises(ValueError):
        workspace.diagnose({"sample_id": "N15_M07_F10_KA09_1", "drop_vibration": "false"})
    with pytest.raises(ValueError):
        workspace.diagnose({"upload": {"name": "../recording.mat", "base64": ""}})


def test_upload_uses_the_same_reader_and_cleans_temporary_file(workspace):
    sample = workspace.samples["N15_M07_F10_KA09_1"]
    r = workspace.diagnose({"upload": {"name": sample["path"].name,
                         "base64": base64.b64encode(sample["path"].read_bytes()).decode()},
                         "drop_current": True, "drop_vibration": True})
    assert r["recording"] == sample["id"]
    assert r["reference_label"] is None and r["split_role"] == "unverified uploaded recording"
    assert r["summary"]["n_accepted"] == 0


def test_http_serves_assets_and_rejects_foreign_origin():
    class Stub:
        def catalog(self):
            return {"samples": []}
        def diagnose(self, payload):
            return {"summary": {"recording_status": "inspection_required"}}
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Stub(), 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(url) as r:
            assert r.status == 200 and b"MotorLab" in r.read()
        with urlopen(url + "/api/health") as r:
            assert json.load(r)["service"] == "motor-fault-workspace"
        for path in ("/app.css", "/app.js"):
            with urlopen(url + path) as r:
                assert r.status == 200
        req = Request(url + "/api/diagnose", data=b"{}", headers={"Origin": "https://example.com"})
        with pytest.raises(HTTPError) as e:
            urlopen(req)
        assert e.value.code == 403
        with pytest.raises(HTTPError) as e:
            urlopen(url + "/../../pyproject.toml")
        assert e.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
