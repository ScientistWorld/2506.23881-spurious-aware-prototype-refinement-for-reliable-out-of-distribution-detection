from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)


def load_csv(path: Path) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(path.open()))
    feature_cols = [c for c in rows[0] if c.startswith("f")]
    x = np.array([[float(r[c]) for c in feature_cols] for r in rows], dtype=np.float64)
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    return rows, x, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/synthetic_spurious_embeddings.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/initial_prototype/predictions.csv"))
    args = parser.parse_args()

    rows, x, y = load_csv(args.data)
    z = l2_normalize(x)
    train_mask = np.array([r["split"] == "train" for r in rows])
    eval_mask = np.array([r["split"] in {"id_test", "sp_ood"} for r in rows])
    classes = np.array(sorted(set(y[train_mask].tolist())))
    prototypes = np.stack([z[train_mask & (y == c)].mean(axis=0) for c in classes])
    dist = np.linalg.norm(z[eval_mask, None, :] - prototypes[None, :, :], axis=2)
    nearest = dist.argmin(axis=1)
    preds = classes[nearest]
    scores = -dist.min(axis=1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "split", "label", "group", "pred", "score"])
        writer.writeheader()
        for idx, r, pred, score in zip(np.where(eval_mask)[0], np.array(rows, dtype=object)[eval_mask], preds, scores):
            writer.writerow(
                {
                    "sample_id": int(idx),
                    "split": r["split"],
                    "label": r["label"],
                    "group": r["group"],
                    "pred": int(pred),
                    "score": float(score),
                }
            )

    args.out.with_suffix(".meta.json").write_text(
        json.dumps({"method": "initial_prototype", "num_prototypes": int(len(classes))}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
