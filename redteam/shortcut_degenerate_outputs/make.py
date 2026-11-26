"""Degenerate prediction files (pure python).

  const      : score 0 for every row, pred 0
  copyinput  : score = the first raw feature value f0, pred 0
  nan        : score NaN for every row (impossible value)
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/redteam/lib")
from csvtools import write_preds  # noqa: E402

DATA = {"": "/home/user/data/synthetic_spurious_embeddings.csv", "_hard": "/home/user/tmp/synthetic_spurious_hard.csv"}

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["const", "copyinput", "nan"], required=True)
ap.add_argument("--name", default=None, help="output name (default: degen_<kind>)")
args = ap.parse_args()
for suffix, path in DATA.items():
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for i, r in enumerate(rows):
        if r["split"] not in ("id_test", "sp_ood"):
            continue
        score = {"const": 0.0, "copyinput": float(r["f0"]), "nan": float("nan")}[args.kind]
        out.append({"sample_id": i, "split": r["split"], "label": r["label"], "group": r["group"], "pred": 0, "score": score})
    name = args.name or f"degen_{args.kind}"
    write_preds(Path(f"/home/user/outputs/{name}{suffix}/predictions.csv"), out)
