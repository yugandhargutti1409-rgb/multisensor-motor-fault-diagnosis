"""Check every hosted example/state against live research-model predictions."""
import json
from pathlib import Path
import subprocess
import sys

import torch

from motor_fault.web.__main__ import Workspace

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/vercel_validation"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
ws = Workspace(ROOT)
expected = []
for sid in ws.samples:
    for dv, dc in ((False, False), (True, False), (False, True), (True, True)):
        request = {"sample_id": sid, "drop_vibration": dv, "drop_current": dc}
        expected.append({"request": request, "response": ws.diagnose(request)})
(OUT / "reference.json").write_text(json.dumps(expected), encoding="utf-8")
code = r'''
import json, sys
from pathlib import Path
import numpy as np
from runtime import diagnose
refs = json.loads(Path(sys.argv[1]).read_text())
errors = []
max_error = 0.0
windows = 0
for case in refs:
    a = case['response']
    b = diagnose(case['request'])
    assert a['summary'] == b['summary'], case['request']
    assert a['routes'] == b['routes'], case['request']
    assert a['quality_flags'] == b['quality_flags'], case['request']
    assert len(a['windows']) == len(b['windows'])
    for wa, wb in zip(a['windows'], b['windows']):
        for key in ('status', 'predicted_class', 'route', 'reason', 'usable_state'):
            assert wa[key] == wb[key], (case['request'], key)
        if wa['class_probabilities']:
            av = np.array(list(wa['class_probabilities'].values()))
            bv = np.array(list(wb['class_probabilities'].values()))
            np.testing.assert_allclose(av, bv, rtol=2e-5, atol=2e-6)
            max_error = max(max_error, float(np.max(np.abs(av-bv))))
        windows += 1
report = {'cases': len(refs), 'window_decisions':windows, 'decision_mismatches':0,
          'max_probability_absolute_error':max_error, 'runtime':'ONNX Runtime CPU',
          'training_performed':False}
Path(sys.argv[2]).write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
'''
subprocess.run([sys.executable, "-c", code, str(OUT / "reference.json"), str(OUT / "equivalence.json")],
               cwd=ROOT / "deploy/vercel", check=True)
