"""Deep k-NN OOD baseline (Sun et al., 2022), the paper's second-best method.

Same predictor contract as method/predict.py:
    python baseline/knn.py --train TRAIN.npz --eval EVAL.npz --out OUT.npz [--k 50]
Score = negative distance to the k-th nearest L2-normalised training embedding
(k = 50, the OpenOOD default the paper's benchmark used); pred = majority class
among those k neighbours.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, default=50)
    args = parser.parse_args()

    train = np.load(args.train)
    z = l2_normalize(train["x"].astype(np.float64))
    y = train["y"].astype(np.int64)
    q = l2_normalize(np.load(args.eval)["x"].astype(np.float64))
    k = min(args.k, len(z))
    classes = np.unique(y)
    scores, preds = [], []
    for start in range(0, len(q), 1024):
        sim = q[start : start + 1024] @ z.T
        nn = np.argsort(-sim, axis=1, kind="stable")[:, :k]
        kth = sim[np.arange(len(nn)), nn[:, -1]]
        scores.append(-np.sqrt(np.clip(2.0 - 2.0 * kth, 0.0, None)))
        votes = (y[nn][:, :, None] == classes[None, None, :]).sum(axis=1)
        preds.append(classes[votes.argmax(axis=1)])
    np.savez(args.out, score=np.concatenate(scores), pred=np.concatenate(preds))


if __name__ == "__main__":
    main()
