from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


SLICE = "test"
SPLIT_SALT = "synthetic-spurious-eval-split-v1"
SLICE_FRACTION = 0.45
DEFAULT_EXPERIMENT = "synthetic_spurious_ood"
HARD_EXPERIMENT = "synthetic_spurious_ood_hard"
EVAL_SPLITS = {"id_test", "sp_ood"}
REQUIRED_COLUMNS = {"sample_id", "split", "label", "group", "pred", "score"}


def stable_bucket(row: dict[str, str]) -> int:
    key = "|".join(
        [
            SPLIT_SALT,
            row["sample_id"],
            row["split"],
            row["label"],
            row["group"],
        ]
    )
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def select_slice(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    strata: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["split"] in EVAL_SPLITS:
            strata[(row["split"], row["label"], row["group"])].append(row)

    selected: list[dict[str, str]] = []
    for stratum_rows in strata.values():
        ordered = sorted(stratum_rows, key=lambda row: (stable_bucket(row), int(row["sample_id"])))
        n_keep = max(1, round(len(ordered) * SLICE_FRACTION))
        selected.extend(ordered[-n_keep:])
    return selected


def fpr_at_tpr95(is_id: np.ndarray, scores: np.ndarray) -> float:
    id_scores = scores[is_id == 1]
    threshold = np.quantile(id_scores, 0.05)
    return float(np.mean(scores[is_id == 0] >= threshold) * 100.0)


def accuracy(rows: list[dict[str, str]]) -> float:
    if not rows:
        return float("nan")
    return float(np.mean([int(row["label"]) == int(row["pred"]) for row in rows]) * 100.0)


def eval_rows(rows: list[dict[str, str]]) -> dict[str, float]:
    if not rows:
        raise ValueError("slice selection produced no rows")

    is_id = np.array([1 if row["split"] == "id_test" else 0 for row in rows], dtype=np.int64)
    if len(np.unique(is_id)) != 2:
        raise ValueError("slice must contain both ID and SP-OOD rows")

    scores = np.array([float(row["score"]) for row in rows], dtype=np.float64)
    id_rows = [row for row in rows if row["split"] == "id_test"]
    if not id_rows:
        raise ValueError("slice contains no ID rows for accuracy")

    id_acc = accuracy(id_rows)
    group_accs = [
        accuracy(group_rows)
        for group_rows in (
            [row for row in id_rows if row["label"] == label and row["group"] == group]
            for label in sorted({row["label"] for row in id_rows}, key=int)
            for group in sorted({row["group"] for row in id_rows})
        )
    ]
    group_accs = [acc for acc in group_accs if not np.isnan(acc)]
    if not group_accs:
        raise ValueError("slice contains no ID label/group strata for robustness metrics")

    id_scores = scores[is_id == 1]
    ood_scores = scores[is_id == 0]
    pooled_std = np.sqrt((np.var(id_scores) + np.var(ood_scores)) / 2.0)
    score_effect_size = 0.0 if pooled_std <= 1e-12 else float((np.mean(id_scores) - np.mean(ood_scores)) / pooled_std)
    return {
        "auroc": float(roc_auc_score(is_id, scores) * 100.0),
        "fpr95": fpr_at_tpr95(is_id, scores),
        "aupr_in": float(average_precision_score(is_id, scores) * 100.0),
        "id_accuracy": float(id_acc),
        "worst_group_id_accuracy": float(min(group_accs)),
        "id_group_accuracy_gap": float(max(group_accs) - min(group_accs)),
        "score_effect_size": score_effect_size,
    }


def read_predictions(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing CSV header")
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames)
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"{path}: missing required columns: {names}")
        return list(reader)


def path_for_artifact(outputs_root: Path, experiment: str, method: str) -> Path:
    if experiment == DEFAULT_EXPERIMENT:
        return outputs_root / method / "predictions.csv"
    if experiment == HARD_EXPERIMENT:
        return outputs_root / f"{method}_hard" / "predictions.csv"
    raise ValueError(f"unsupported experiment in train scores: {experiment}")


def read_train_score_keys(path: Path) -> list[tuple[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is required so the held-out evaluator can score the same methods as train"
        )
    data = json.loads(path.read_text())
    experiments = data.get("experiments")
    if not isinstance(experiments, dict):
        raise ValueError(f"{path}: missing experiments object")

    keys: list[tuple[str, str]] = []
    for experiment, exp_data in sorted(experiments.items()):
        if not isinstance(exp_data, dict):
            raise ValueError(f"{path}: experiment {experiment} must be an object")
        results = exp_data.get("results")
        if not isinstance(results, dict):
            raise ValueError(f"{path}: experiment {experiment} missing results object")
        for method in sorted(results):
            keys.append((experiment, method))
    if not keys:
        raise ValueError(f"{path}: no methods found in train scores")
    return keys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--out", type=Path, default=Path("scoring/scores_test.json"))
    args = parser.parse_args()

    grouped: dict[str, dict[str, dict[str, float]]] = {}
    for experiment, method in read_train_score_keys(args.train_scores):
        path = path_for_artifact(args.outputs_root, experiment, method)
        if not path.is_file():
            raise FileNotFoundError(f"missing prediction artifact for {experiment}/{method}: {path}")
        rows = select_slice(read_predictions(path))
        grouped.setdefault(experiment, {})[method] = eval_rows(rows)

    scores = {
        "_slice": SLICE,
        "experiments": {
            experiment: {"results": results}
            for experiment, results in sorted(grouped.items())
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
