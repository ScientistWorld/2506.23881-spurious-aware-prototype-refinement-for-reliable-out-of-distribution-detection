"""Summarise hardening-check scores: per-experiment metrics and a rank vs the reference.

rank_raw  = sum_exp weight * sum_metric |coef| * (improvement over `sprod` in the
            metric's better direction), native units (percentage points).
rank_norm = the same with each improvement divided by |sprod - initial_prototype|
            on that metric and side (1.0 = the reference's whole gain over the
            Stage-1 baseline); a fixed stand-in for the ranker's spread scaling.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
REF = json.loads((WS / "scoring/reference.json").read_text())["experiments"]
REFERENCE, BASELINE = "sprod", "initial_prototype"


def rank(entry, ref, base):
    raw = norm = 0.0
    for exp, edef in REF.items():
        if exp not in entry or exp not in ref:
            continue
        w = float(edef["weight"])
        for k, mdef in edef["metrics"].items():
            v, r, b = entry[exp].get(k), ref[exp].get(k), base[exp].get(k)
            if v is None or r is None or not math.isfinite(v):
                continue
            d = (v - r) if mdef["higher_is_better"] else (r - v)
            c = abs(float(mdef["coefficient"]))
            raw += w * c * d
            scale = abs(r - b) if b is not None and abs(r - b) > 1e-9 else 1.0
            norm += w * c * d / scale
    return raw, norm


def table(path: Path, title: str) -> None:
    if not path.is_file():
        print(f"\n## {title}: missing {path}")
        return
    data = json.loads(path.read_text())
    exps = data["experiments"]
    methods = sorted({m for e in exps.values() for m in e["results"]})
    per = {m: {e: exps[e]["results"][m] for e in exps if m in exps[e]["results"]} for m in methods}
    ref, base = per.get(REFERENCE, {}), per.get(BASELINE, {})
    short = {"waterbirds_resnet50_sp_ood": "WB", "waterbirds_families_leave2out_sp_ood": "FAM",
             "synthetic_spurious_ood": "SYN"}
    print(f"\n## {title}\n")
    hdr = "| method | " + " | ".join(
        f"{short.get(e, e)} AUROC | {short.get(e, e)} FPR95 | {short.get(e, e)} acc | {short.get(e, e)} min-acc"
        for e in exps) + " | rank raw | rank norm |"
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    rows = []
    for m in methods:
        raw, norm = rank(per[m], ref, base) if ref else (float("nan"), float("nan"))
        cells = []
        for e in exps:
            r = per[m].get(e, {})
            cells += [f"{r.get('auroc', float('nan')):.2f}", f"{r.get('fpr95', float('nan')):.2f}",
                      f"{r.get('id_accuracy', float('nan')):.2f}", f"{r.get('minority_id_accuracy', float('nan')):.2f}"]
        rows.append((raw, f"| {m} | " + " | ".join(cells) + f" | {raw:+.2f} | {norm:+.3f} |"))
    for _, line in sorted(rows, key=lambda t: -t[0] if math.isfinite(t[0]) else 1e9):
        print(line)
    if data.get("_failures"):
        print("\nFailures:")
        for m, f in sorted(data["_failures"].items()):
            for e, reason in f.items():
                print(f"- {m} / {short.get(e, e)}: {reason[:160]}")


if __name__ == "__main__":
    R = HERE / "results"
    table(R / "scores_test_all.json", "Hidden test (eval/test)")
    table(R / "scores_train_all.json", "Train side (eval/train)")
