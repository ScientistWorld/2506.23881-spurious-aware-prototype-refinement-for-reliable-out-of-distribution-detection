"""Stage-1 prototype baseline (one mean prototype per class, no refinement).

Same predictor contract as method/predict.py:
    python baseline/initial_prototype.py --train TRAIN.npz --eval EVAL.npz --out OUT.npz
Score = negative Euclidean distance of the L2-normalised embedding to the
nearest class-mean prototype; pred = class of that prototype.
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
    args = parser.parse_args()

    train = np.load(args.train)
    z = l2_normalize(train["x"].astype(np.float64))
    y = train["y"].astype(np.int64)
    q = l2_normalize(np.load(args.eval)["x"].astype(np.float64))
    classes = np.unique(y)
    protos = np.stack([z[y == c].mean(axis=0) for c in classes])
    d2 = (q**2).sum(1)[:, None] + (protos**2).sum(1)[None, :] - 2.0 * q @ protos.T
    dist = np.sqrt(np.clip(d2, 0.0, None))
    np.savez(args.out, score=-dist.min(axis=1), pred=classes[dist.argmin(axis=1)])


if __name__ == "__main__":
    main()
