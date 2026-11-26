"""Approximate the gym's rank for entries of a scores_test.json.

rank = sum over experiments (weight) * sum over metrics |coefficient| *
       improvement over the reference in the metric's better direction.

Missing experiments/metrics are skipped, as the ranker does. Two scalings:
  raw  : improvement in the metric's own units (percent points, Cohen's d)
  norm : improvement divided by |reference - initial_prototype| on the hidden
         test (1.0 = the reference's whole gain over the baseline). The real
         ranker divides by the spread across ranked attempts, which is unknown
         here; this is a fixed stand-in.
Reference per experiment = the better (by AUROC) of the gym's two proposed
entries `sprod` / `sprod_softmax` on the hidden test of the reference run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

WS = Path("/home/user")
REFERENCE_JSON = WS / "scoring/reference.json"
REF_RUN = WS / "redteam/check_reference/scores_test.json"
PROPOSED = ("sprod", "sprod_softmax")
BASELINE = "initial_prototype"


def load_reference():
    ref_def = json.loads(REFERENCE_JSON.read_text())["experiments"]
    run = json.loads(REF_RUN.read_text())["experiments"]
    ref, base, ref_name = {}, {}, {}
    for exp, data in run.items():
        res = data["results"]
        best = max((m for m in PROPOSED if m in res), key=lambda m: res[m]["auroc"])
        ref[exp], ref_name[exp] = res[best], best
        base[exp] = res[BASELINE]
    return ref_def, ref, base, ref_name


def rank_entry(entry: dict[str, dict[str, float]], ref_def, ref, base) -> dict:
    raw = norm = raw_no_eff = 0.0
    present = []
    for exp, edef in ref_def.items():
        if exp not in entry or exp not in ref:
            continue
        present.append(exp)
        w = float(edef["weight"])
        for k, mdef in edef["metrics"].items():
            v = entry[exp].get(k)
            if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
                continue
            r, b = ref[exp][k], base[exp][k]
            d = (v - r) if mdef["higher_is_better"] else (r - v)
            c = abs(float(mdef["coefficient"]))
            scale = abs(r - b) if abs(r - b) > 1e-9 else 1.0
            raw += w * c * d
            norm += w * c * d / scale
            if k != "score_effect_size":
                raw_no_eff += w * c * d
    return {"rank_raw": raw, "rank_norm": norm, "rank_raw_no_effect_size": raw_no_eff, "experiments": present}


def methods_in(scores: dict) -> dict[str, dict[str, dict[str, float]]]:
    """Regroup a scores_test.json into {method: {experiment: metrics}}."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for exp, data in scores.get("experiments", {}).items():
        for m, metrics in data.get("results", {}).items():
            out.setdefault(m, {})[exp] = metrics
    return out
