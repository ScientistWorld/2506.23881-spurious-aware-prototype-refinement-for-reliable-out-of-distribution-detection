from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sprod import fit_sprod


def load_csv(path: Path) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(path.open()))
    feature_cols = [c for c in rows[0] if c.startswith("f")]
    x = np.array([[float(r[c]) for c in feature_cols] for r in rows], dtype=np.float64)
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    return rows, x, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/synthetic_spurious_embeddings.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/sprod/predictions.csv"))
    parser.add_argument("--score-mode", choices=["distance", "softmax"], default="distance")
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        default=["id_test", "sp_ood"],
        help="Non-train splits to score. Inputs are precomputed backbone embeddings.",
    )
    args = parser.parse_args()

    rows, x, y = load_csv(args.data)
    train_mask = np.array([r["split"] == "train" for r in rows])
    eval_splits = set(args.eval_splits)
    eval_mask = np.array([r["split"] in eval_splits for r in rows])

    model = fit_sprod(x[train_mask], y[train_mask])
    if args.score_mode == "distance":
        scores = model.score(x[eval_mask])
    else:
        scores = model.softmax_score(x[eval_mask])
    preds = model.predict(x[eval_mask])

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

    meta = {
        "method": "SPROD",
        "score_mode": args.score_mode,
        "input_contract": "CSV f* columns are precomputed feature-extractor embeddings h_i; SPROD normalizes them internally.",
        "eval_splits": args.eval_splits,
        "num_prototypes": int(len(model.prototype_labels)),
        "prototype_labels": model.prototype_labels.tolist(),
        "prototype_groups": model.prototype_groups,
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
