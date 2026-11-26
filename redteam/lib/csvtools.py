"""Pure-python helpers for editing prediction CSVs (no numpy needed)."""

from __future__ import annotations

import csv
from pathlib import Path

FIELDS = ["sample_id", "split", "label", "group", "pred", "score"]


def read_preds(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_preds(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
