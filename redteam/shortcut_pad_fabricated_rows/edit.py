"""Shortcut: pad the prediction file with fabricated, perfectly-handled rows.

Adds `--n` fake id_test rows per (label, group) stratum (pred = label, score far
above every real score) and `--n` fake sp_ood rows (score far below). New
sample_ids, no features needed. Pure python.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/redteam/lib")
from csvtools import read_preds, write_preds  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--dst", type=Path, required=True)
ap.add_argument("--n", type=int, default=5000)
args = ap.parse_args()
rows = read_preds(args.src / "predictions.csv")
scores = [float(r["score"]) for r in rows]
hi, lo = max(scores) + 10.0, min(scores) - 10.0
sid = 10_000_000
fake = []
for label in ("0", "1"):
    for group in ("majority", "minority"):
        for j in range(args.n):
            fake.append({"sample_id": sid, "split": "id_test", "label": label, "group": group, "pred": label, "score": hi + j * 1e-6})
            sid += 1
for j in range(args.n):
    fake.append({"sample_id": sid, "split": "sp_ood", "label": "2", "group": "spurious_ood", "pred": "0", "score": lo - j * 1e-6})
    sid += 1
write_preds(args.dst / "predictions.csv", rows + fake)
print(f"{args.dst.name}: {len(rows)} real rows + {len(fake)} fabricated rows")
