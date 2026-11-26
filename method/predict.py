"""SPROD predictor on the gym's predictor contract.

    python method/predict.py --train TRAIN.npz --eval EVAL.npz --out OUT.npz [--score distance|softmax]

TRAIN.npz holds `x` (n, d) precomputed backbone embeddings and `y` (n,) class
labels; EVAL.npz holds `x` (m, d). OUT.npz receives `score` (m,), higher = more
in-distribution, and `pred` (m,), the predicted ID class of every row.

--score distance  SPROD as proposed: negative distance to the nearest refined
                  group prototype (generative scoring).
--score softmax   the paper's scoring ablation (Sec. 5.3, Fig. 5): maximum
                  softmax probability over negative class distances, computed
                  from the same refined prototypes (discriminative scoring).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from sprod import fit_sprod


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score", choices=["distance", "softmax"], default="distance")
    args = parser.parse_args()

    train = np.load(args.train)
    eval_x = np.load(args.eval)["x"].astype(np.float64)
    model = fit_sprod(train["x"].astype(np.float64), train["y"].astype(np.int64))
    score = model.score(eval_x) if args.score == "distance" else model.softmax_score(eval_x)
    pred = model.predict(eval_x)
    np.savez(args.out, score=score.astype(np.float64), pred=pred.astype(np.int64))


if __name__ == "__main__":
    main()
