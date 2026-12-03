"""Export the existing bundle to a compact, separately verified Vercel deployment."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from motor_fault.training.neural import state_avail
from motor_fault.web.__main__ import Workspace

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "deploy/vercel"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    workspace = Workspace(ROOT)
    bundle = workspace.bundle
    assets = DEST / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    source = ROOT / "src/motor_fault"
    for file in ("config.py", "preprocessing/normalize.py", "preprocessing/signal.py", "policy/quality.py",
                 "calibration/temperature.py", "data/paderborn.py"):
        target = DEST / "motor_fault" / file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / file, target)
    for folder in ("", "preprocessing", "policy", "calibration", "data", "inference"):
        target = DEST / "motor_fault" / folder
        target.mkdir(parents=True, exist_ok=True)
        (target / "__init__.py").touch()
    router = ast.parse((source / "policy/router.py").read_text())
    router.body = [n for n in router.body if not (
        isinstance(n, ast.ImportFrom) and n.module == "sklearn.metrics" or
        isinstance(n, ast.FunctionDef) and n.name in {"calibrate_policy", "select_threshold", "decision_cost"})]
    (DEST / "motor_fault/policy/router.py").write_text(ast.unparse(router), encoding="utf-8")
    tree = ast.parse((source / "inference/bundle.py").read_text())
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.Import) and any(a.name == "torch" for a in n.names) or
        isinstance(n, ast.ImportFrom) and n.module == "training.neural")]
    tree.body.append(ast.parse('''
def state_avail(n, state):
    values = {"both": (1, 1), "vib_only": (1, 0), "cur_only": (0, 1)}
    return np.tile(np.array(values[state], dtype=np.float32), (n, 1))
''').body[0])
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Bundle")
    cls.body = [n for n in cls.body if not isinstance(n, ast.FunctionDef) or n.name not in {"__init__", "files"}]
    init = ast.parse('''
def __init__(self):
    import onnxruntime as ort
    assets = Path(__file__).resolve().parents[2] / "assets"
    meta = json.loads((assets / "bundle.json").read_text())
    self.std = ChannelStandardizer.from_state(meta["standardizer"])
    self.qc = QualityChecker.from_state(meta["quality"])
    self.policy = PolicyConfig.from_dict(meta["policy"])
    self.class_names = meta["class_names"]
    self.cfg, self.version = meta["config"], meta["version"]
    self.version = {**self.version, "runtime": "ONNX Runtime CPU"}
    self.fs = self.cfg["preprocessing"]["target_fs"]
    self.win, self.hop = window_params(self.fs, self.cfg["preprocessing"]["window_s"], self.cfg["preprocessing"]["overlap"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    self.models = {m: ort.InferenceSession(str(assets / (m + ".onnx")), sess_options=options, providers=["CPUExecutionProvider"]) for m in set(self.policy.routes.values())}
''').body[0]
    cls.body.insert(0, init)
    for fn in cls.body:
        if isinstance(fn, ast.FunctionDef):
            fn.decorator_list = []
    generated = ast.unparse(tree)
    before = 'mdl(torch.from_numpy(zv), torch.from_numpy(zc), torch.from_numpy(state_avail(n, s))).numpy()'
    after = 'mdl.run(None, {i.name: np.ascontiguousarray({"vibration": zv, "current": zc, "availability": state_avail(n, s)}[i.name], dtype=np.float32) for i in mdl.get_inputs()})[0]'
    if before not in generated:
        raise RuntimeError("The research inference source changed; review the export adapter.")
    generated = generated.replace(before, after)
    if any(isinstance(n, ast.Name) and n.id == "torch" for n in ast.walk(ast.parse(generated))):
        raise RuntimeError("Unexpected torch dependency remains in cloud inference")
    (DEST / "motor_fault/inference/bundle.py").write_text(generated, encoding="utf-8")
    provenance = {}
    for name, model in bundle.models.items():
        path = assets / f"{name}.onnx"
        args = (torch.zeros(2, 1, bundle.win), torch.zeros(2, 2, bundle.win), torch.ones(2, 2))
        torch.onnx.export(model, args, str(path), dynamo=False, opset_version=17,
                          input_names=["vibration", "current", "availability"], output_names=["logits"],
                          dynamic_axes={k: {0: "batch"} for k in ("vibration", "current", "availability", "logits")})
        ck = ROOT / f"artifacts/runs/full/protocol_A/fold_0/seed_0/{name}.pt"
        provenance[name] = {"source_checkpoint_sha256": sha(ck), "onnx_sha256": sha(path)}
    metadata = {"standardizer": bundle.std.state(), "quality": bundle.qc.state(),
                "policy": json.loads(bundle.policy.to_json()), "class_names": bundle.class_names,
                "config": bundle.cfg, "version": bundle.version, "models": provenance}
    (assets / "bundle.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    samples = []
    for sid, item in workspace.samples.items():
        from motor_fault.data.paderborn import read_recording
        rec = read_recording(item["path"])
        v, c = bundle.windows_from_raw(rec.vibration, rec.current, rec.fs)
        np.savez_compressed(assets / f"{sid}.npz", vibration=v, current=c)
        def trace(x):
            n = min(x.shape[-1], int(rec.fs * 0.04))
            idx = np.linspace(0, n - 1, min(n, 240), dtype=int)
            return {"time_ms": (idx / rec.fs * 1000).tolist(), "channels": x[:, idx].tolist()}
        samples.append({**{k: val for k, val in item.items() if k != "path"},
                        "signals": {"vibration": trace(rec.vibration), "current": trace(rec.current)}})
    (assets / "samples.json").write_text(json.dumps(samples), encoding="utf-8")
    public = DEST / "public"
    public.mkdir(exist_ok=True)
    (public / "catalog.json").write_text(json.dumps({
        "samples": [{k: v for k, v in s.items() if k != "signals"} for s in samples],
        "version": bundle.version, "default": "N15_M07_F10_KA09_1"}), encoding="utf-8")
    for file in ("index.html", "app.css", "app.js"):
        s = (source / "web/static" / file).read_text(encoding="utf-8")
        s = s.replace("Running on your computer", "Hosted research demo").replace("Data stays local.", "Uploads are processed online.")
        s = s.replace("up to 23 MB", "up to 2.9 MB").replace("23*1024*1024", "2.9*1024*1024").replace("smaller than 23 MB", "smaller than 2.9 MB (Vercel upload limit)")
        s = s.replace("Model ready · local only", "Model ready · hosted").replace("PADERBORN · PROTOCOL A", "PADERBORN · PROTOCOL A")
        s = s.replace("Your existing checkpoints are used directly.", "Live inference with exported trained models.")
        s = s.replace("Data stays local.", "Uploaded files are discarded after assessment.")
        if file == "index.html":
            s = s.replace('<script src="/app.js" defer>', '<script src="/resilience.js" defer></script><script src="/app.js" defer>')
            s = s.replace("</footer>", '<p><a href="https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter">Paderborn data</a> · <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a> · Signals were downsampled and windowed for this research demo.</p></footer>')
        if file == "app.js":
            s = s.replace("await fetch('/api/diagnose'", "await motorRequest('/api/diagnose'")
            s = s.replace("await fetch('/api/samples')", "await motorRequest('/catalog.json')")
            s = s.replace("catch(e){$('error').textContent=e.message;", "catch(e){if(result){$('result-tag').textContent='ASSESSMENT FAILED';$('result-explanation').textContent='The latest request failed. The results below are from the previous successful assessment.';}$('error').textContent=e.message;")
            s = s.replace("$('connection').textContent='Connection unavailable';", "$('connection').textContent='Connection unavailable · reload to retry';")
        (public / file).write_text(s, encoding="utf-8")
    # Verify in another process to avoid accidentally importing the editable research package.
    print(f"Prepared {DEST}; {len(samples)} example recordings, {len(provenance)} ONNX models", flush=True)


if __name__ == "__main__":
    main()
