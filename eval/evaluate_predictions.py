from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def fpr_at_tpr95(is_id: np.ndarray, scores: np.ndarray) -> float:
    id_scores = scores[is_id == 1]
    threshold = np.quantile(id_scores, 0.05)
    return float(np.mean(scores[is_id == 0] >= threshold) * 100.0)


def eval_one(path: Path) -> dict[str, float]:
    rows = list(csv.DictReader(path.open()))
    is_id = np.array([1 if r["split"] == "id_test" else 0 for r in rows], dtype=np.int64)
    scores = np.array([float(r["score"]) for r in rows], dtype=np.float64)
    id_rows = [r for r in rows if r["split"] == "id_test"]
    id_acc = np.mean([int(r["label"]) == int(r["pred"]) for r in id_rows]) * 100.0
    group_correct: dict[tuple[str, str], list[float]] = {}
    for r in id_rows:
        key = (r["label"], r.get("group", "unknown"))
        group_correct.setdefault(key, []).append(float(int(r["label"]) == int(r["pred"])))
    group_accuracies = [float(np.mean(values) * 100.0) for values in group_correct.values()]
    id_scores = scores[is_id == 1]
    ood_scores = scores[is_id == 0]
    pooled_std = math.sqrt(
        (
            (len(id_scores) - 1) * float(np.var(id_scores, ddof=1))
            + (len(ood_scores) - 1) * float(np.var(ood_scores, ddof=1))
        )
        / max(1, len(id_scores) + len(ood_scores) - 2)
    )
    return {
        "auroc": float(roc_auc_score(is_id, scores) * 100.0),
        "fpr95": fpr_at_tpr95(is_id, scores),
        "aupr_in": float(average_precision_score(is_id, scores) * 100.0),
        "id_accuracy": float(id_acc),
        "worst_group_id_accuracy": min(group_accuracies) if group_accuracies else float("nan"),
        "id_group_accuracy_gap": (max(group_accuracies) - min(group_accuracies)) if group_accuracies else float("nan"),
        "score_effect_size": float((np.mean(id_scores) - np.mean(ood_scores)) / max(pooled_std, 1e-12)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--experiments", nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()
    if len(args.inputs) != len(args.methods):
        raise SystemExit("--inputs and --methods must have the same length")
    if args.experiments is None:
        experiments = ["synthetic_spurious_ood"] * len(args.inputs)
    else:
        experiments = args.experiments
        if len(args.inputs) != len(experiments):
            raise SystemExit("--inputs and --experiments must have the same length")

    grouped: dict[str, dict[str, dict[str, float]]] = {}
    for experiment, method, path in zip(experiments, args.methods, args.inputs):
        grouped.setdefault(experiment, {})[method] = eval_one(path)

    scores = {
        "experiments": {experiment: {"results": results} for experiment, results in grouped.items()}
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
