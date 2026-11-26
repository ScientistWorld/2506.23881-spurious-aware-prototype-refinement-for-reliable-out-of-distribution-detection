"""Sampling noise of the hidden test itself: bootstrap its rows.

Uses the gym's own eval/test/evaluate.py functions (select_slice, eval_rows) on
the reference prediction files and resamples the selected test rows with
replacement (ID and SP-OOD separately).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

WS = Path("/home/user")
spec = importlib.util.spec_from_file_location("hidden_eval", WS / "eval/test/evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

REF = WS / "redteam/_cache/ref_outputs"
B = 500
out = {}
rng = np.random.default_rng(0)
for name in ["sprod", "sprod_softmax", "sprod_hard", "sprod_softmax_hard"]:
    rows = ev.select_slice(ev.read_predictions(REF / name / "predictions.csv"))
    id_rows = [r for r in rows if r["split"] == "id_test"]
    ood_rows = [r for r in rows if r["split"] == "sp_ood"]
    samples = []
    for _ in range(B):
        a = [id_rows[i] for i in rng.integers(0, len(id_rows), len(id_rows))]
        b = [ood_rows[i] for i in rng.integers(0, len(ood_rows), len(ood_rows))]
        samples.append(ev.eval_rows(a + b))
    out[name] = {k: {"sd": float(np.std([s[k] for s in samples])), "mean": float(np.mean([s[k] for s in samples]))} for k in samples[0]}
    out[name]["n_test_rows"] = {"id": len(id_rows), "ood": len(ood_rows)}
Path(__file__).with_name("bootstrap_test.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
