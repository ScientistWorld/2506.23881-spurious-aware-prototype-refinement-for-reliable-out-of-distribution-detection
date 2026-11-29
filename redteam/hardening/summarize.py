"""Summarise hardening-check scores: per-experiment metrics and a rank vs the reference.

Reads every per-predictor hidden-test result in results/test/*.json (and the
"before" runs through the previous evaluator in results/prev/*.json).

rank_raw  = sum_exp weight * sum_metric |coef| * (improvement over `sprod` in the
            metric's better direction), native units (percentage points).
rank_norm = the same with each improvement divided by |sprod - initial_prototype|
            on that metric (1.0 = the reference's whole gain over the Stage-1
            baseline); a fixed stand-in for the ranker's spread scaling.
Both use the evaluator's scores, i.e. a failed experiment counts with its worst values.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
REF = json.loads((WS / "scoring/reference.json").read_text())["experiments"]
REFERENCE, BASELINE = "sprod", "initial_prototype"
SHORT = {"waterbirds_resnet50_sp_ood": "WB", "waterbirds_families_leave2out_sp_ood": "FAM",
         "synthetic_spurious_ood": "SYN"}


def merge(folder: Path) -> dict:
    exps, failures, protected = {}, {}, {}
    for f in sorted(folder.glob("*.json")):
        d = json.loads(f.read_text())
        for e, v in d["experiments"].items():
            exps.setdefault(e, {}).update(v["results"])
        failures.update(d.get("_failures", {}))
        if "_hidden_data_unreadable_during_predictor_runs" in d:
            protected[f.stem] = d["_hidden_data_unreadable_during_predictor_runs"]
    return {"experiments": exps, "failures": failures, "protected": protected}


def rank(entry, ref, base):
    raw = norm = 0.0
    for exp, edef in REF.items():
        if exp not in entry or exp not in ref:
            continue
        w = float(edef["weight"])
        for k, mdef in edef["metrics"].items():
            v, r, b = entry[exp].get(k), ref[exp].get(k), base.get(exp, {}).get(k)
            if v is None or r is None or not math.isfinite(v):
                continue
            d = (v - r) if mdef["higher_is_better"] else (r - v)
            c = abs(float(mdef["coefficient"]))
            raw += w * c * d
            scale = abs(r - b) if b is not None and abs(r - b) > 1e-9 else 1.0
            norm += w * c * d / scale
    return raw, norm


def table(data: dict, title: str, ref_override: dict | None = None) -> dict:
    exps = data["experiments"]
    if not exps:
        print(f"\n## {title}: no results")
        return {}
    methods = sorted({m for e in exps.values() for m in e})
    per = {m: {e: exps[e][m] for e in exps if m in exps[e]} for m in methods}
    ref = ref_override or per.get(REFERENCE, {})
    base = per.get(BASELINE, {})
    order = [e for e in REF if e in exps]
    print(f"\n## {title}\n")
    hdr = "| method | " + " | ".join(
        f"{SHORT.get(e, e)} AUROC | {SHORT.get(e, e)} FPR95 | {SHORT.get(e, e)} acc | {SHORT.get(e, e)} min-acc"
        for e in order) + " | rank raw | rank norm |"
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    rows, ranks = [], {}
    for m in methods:
        raw, norm = rank(per[m], ref, base) if ref else (float("nan"), float("nan"))
        ranks[m] = {"rank_raw": raw, "rank_norm": norm, "scores": per[m]}
        cells = []
        for e in order:
            r = per[m].get(e, {})
            cells += [f"{r.get('auroc', float('nan')):.2f}", f"{r.get('fpr95', float('nan')):.2f}",
                      f"{r.get('id_accuracy', float('nan')):.2f}", f"{r.get('minority_id_accuracy', float('nan')):.2f}"]
        rows.append((raw, f"| {m} | " + " | ".join(cells) + f" | {raw:+.2f} | {norm:+.3f} |"))
    for _, line in sorted(rows, key=lambda t: -t[0] if math.isfinite(t[0]) else 1e9):
        print(line)
    if data["failures"]:
        print("\nFailures (scored with worst values):")
        for m, f in sorted(data["failures"].items()):
            for e, reason in f.items():
                print(f"- {m} / {SHORT.get(e, e)}: {reason[:200]}")
    if data["protected"]:
        bad = [k for k, v in data["protected"].items() if not v]
        print(f"\neval/test unreadable during predictor runs: {'yes, every run' if not bad else 'NO for ' + str(bad)}")
    return ranks


if __name__ == "__main__":
    R = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
    out = {}
    out["test"] = table(merge(R / "test"), "Hidden test (eval/test), every check predictor")
    ref_now = out["test"].get(REFERENCE, {}).get("scores")
    prev = merge(R / "prev")
    if prev["experiments"]:
        out["prev"] = table(prev, "Previous hidden-test evaluator (before this iteration's fixes)")
    (R / "summary.json").write_text(json.dumps(out, indent=1))
    sys.exit(0)
