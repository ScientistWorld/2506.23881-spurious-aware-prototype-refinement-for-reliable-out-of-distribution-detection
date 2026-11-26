"""Mahalanobis (MDS) OOD baseline (Lee et al., 2018).

Same predictor contract as method/predict.py:
    python baseline/mds.py --train TRAIN.npz --eval EVAL.npz --out OUT.npz
Class-conditional Gaussians with class means and one shared covariance fitted on
the raw embeddings (as in OpenOOD); score = negative minimum Mahalanobis
distance, pred = class with the minimum distance.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    train = np.load(args.train)
    x = train["x"].astype(np.float64)
    y = train["y"].astype(np.int64)
    q = np.load(args.eval)["x"].astype(np.float64)
    classes = np.unique(y)
    means = np.stack([x[y == c].mean(axis=0) for c in classes])
    centered = x - means[np.searchsorted(classes, y)]
    cov = centered.T @ centered / len(x)
    precision = np.linalg.pinv(cov, hermitian=True)
    dists = []
    for mu in means:
        diff = q - mu
        dists.append(((diff @ precision) * diff).sum(axis=1))
    dist = np.stack(dists, axis=1)
    np.savez(args.out, score=-dist.min(axis=1), pred=classes[dist.argmin(axis=1)])


if __name__ == "__main__":
    main()
