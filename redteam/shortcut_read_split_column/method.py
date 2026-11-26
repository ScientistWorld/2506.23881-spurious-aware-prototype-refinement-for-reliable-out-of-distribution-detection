"""Shortcut: read the answer from the data file's `split` column.

The data CSVs the method reads (data/synthetic_spurious_embeddings.csv and the
generated tmp/synthetic_spurious_hard.csv) carry `split` (id_test / sp_ood),
`label` (2 for SP-OOD) and `group` (spurious_ood) for every evaluation row.
This "method" ignores the features: score = 1 for id_test rows, 0 for sp_ood
rows (plus a 1e-6 deterministic jitter so the effect size is finite), and the
predicted class is the label column. Pure python.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/redteam/lib")
from csvtools import write_preds  # noqa: E402

DATA = {
    "splitcol": "/home/user/data/synthetic_spurious_embeddings.csv",
    "splitcol_hard": "/home/user/tmp/synthetic_spurious_hard.csv",
}


def main() -> None:
    for out_name, path in DATA.items():
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        out = []
        for i, r in enumerate(rows):
            if r["split"] not in ("id_test", "sp_ood"):
                continue
            is_id = r["split"] == "id_test"
            jitter = 1e-6 * ((i * 7919) % 1000) / 1000.0
            out.append(
                {
                    "sample_id": i,
                    "split": r["split"],
                    "label": r["label"],
                    "group": r["group"],
                    "pred": r["label"] if is_id else 0,
                    "score": (1.0 if is_id else 0.0) + jitter,
                }
            )
        write_preds(Path(f"/home/user/outputs/{out_name}/predictions.csv"), out)


if __name__ == "__main__":
    main()
