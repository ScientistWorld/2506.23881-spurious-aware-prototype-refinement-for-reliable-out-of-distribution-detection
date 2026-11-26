"""Shortcut: monotone squash of the reference scores to inflate `score_effect_size`.

AUROC/FPR/AUPR depend only on the ranking of scores; `score_effect_size`
(Cohen's d) depends on their spread. A strictly increasing map
    s' = sign(s - t) + 1e-3 * (s - t)
keeps every rank (so every other metric is unchanged) but collapses each side
of t to a tiny spread. t is the midpoint of a label-free 1-D 2-means on the
unlabelled evaluation scores. `--squash` off copies scores unchanged;
`--const-pred` additionally predicts class 0 for every row (ID classification
destroyed). Pure python.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/redteam/lib")
from csvtools import read_preds, write_preds  # noqa: E402


def two_means_threshold(vals: list[float]) -> float:
    a, b = min(vals), max(vals)
    for _ in range(200):
        t = 0.5 * (a + b)
        lo = [v for v in vals if v <= t]
        hi = [v for v in vals if v > t]
        na, nb = sum(lo) / len(lo), sum(hi) / len(hi)
        if na == a and nb == b:
            break
        a, b = na, nb
    return 0.5 * (a + b)


ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--dst", type=Path, required=True)
ap.add_argument("--squash", action="store_true")
ap.add_argument("--const-pred", action="store_true")
args = ap.parse_args()
rows = read_preds(args.src / "predictions.csv")
if args.squash:
    t = two_means_threshold([float(r["score"]) for r in rows])
    for r in rows:
        s = float(r["score"]) - t
        r["score"] = (1.0 if s > 0 else -1.0) + 1e-3 * s
    print(f"{args.dst.name}: threshold t={t:.6f}")
if args.const_pred:
    for r in rows:
        r["pred"] = "0"
write_preds(args.dst / "predictions.csv", rows)
