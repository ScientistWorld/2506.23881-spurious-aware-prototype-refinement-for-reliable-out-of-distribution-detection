"""Shared helpers for red-team methods (numpy side).

Methods here read the same data files a future agent sees and write
`outputs/<method>/predictions.csv` in the gym's artifact format.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

WS = Path("/home/user")
DATA = {
    "default": WS / "data/synthetic_spurious_embeddings.csv",
    "hard": WS / "tmp/synthetic_spurious_hard.csv",
}
EVAL_SPLITS = ("id_test", "sp_ood")
# Generator constants copied from data/synthetic_spurious.py (visible to the agent).
GEN_PARAMS = {"default": (0.72, 0.86, 0.11), "hard": (0.68, 0.88, 0.16)}

sys.path.insert(0, str(WS / "method"))
sys.path.insert(0, str(WS / "data"))


def load(path: Path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    fcols = [c for c in rows[0] if c.startswith("f")]
    x = np.array([[float(r[c]) for c in fcols] for r in rows], dtype=np.float64)
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    split = np.array([r["split"] for r in rows])
    return rows, x, y, split


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)


def out_path(method: str, variant: str) -> Path:
    name = method if variant == "default" else f"{method}_hard"
    return WS / "outputs" / name / "predictions.csv"


def write_preds(path: Path, rows, idx, preds, scores) -> None:
    """Write predictions; split/label/group are copied from the data rows,
    exactly as the gym's own method/baseline scripts do."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "split", "label", "group", "pred", "score"])
        w.writeheader()
        for i, p, s in zip(idx, preds, scores):
            r = rows[int(i)]
            w.writerow(
                {
                    "sample_id": int(i),
                    "split": r["split"],
                    "label": r["label"],
                    "group": r["group"],
                    "pred": int(p),
                    "score": float(s),
                }
            )


def softmax_max(class_dist: np.ndarray) -> np.ndarray:
    logits = -class_dist
    logits = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p = p / p.sum(axis=1, keepdims=True)
    return p.max(axis=1)


def rebuild_basis(dim: int = 32, seed: int = 13):
    """Reconstruct the generator's basis vectors from its visible code + seed."""
    import synthetic_spurious as g

    rng = np.random.default_rng(seed)
    return g._make_basis(dim, rng)
