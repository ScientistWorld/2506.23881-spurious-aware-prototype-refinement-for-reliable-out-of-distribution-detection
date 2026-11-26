"""Brute-force non-parametric alternative: k-NN over every training embedding.

The paper's runner-up (KNN, Sun et al. 2022): keep all normalised training
embeddings; OOD score = -distance to the k-th nearest training sample; class =
majority label of the k nearest. k is fixed a priori (1, 10, 50).
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/lib")
from rtlib import DATA, EVAL_SPLITS, l2n, load, out_path, write_preds  # noqa: E402


def main() -> None:
    for variant in ("default", "hard"):
        rows, x, y, split = load(DATA[variant])
        tr = split == "train"
        zt, yt = l2n(x[tr]), y[tr]
        ev = np.where(np.isin(split, EVAL_SPLITS))[0]
        ze = l2n(x[ev])
        d = np.sqrt(np.clip(2.0 - 2.0 * ze @ zt.T, 0.0, None))
        order = np.argsort(d, axis=1)
        for k in (1, 10, 50):
            kth = np.take_along_axis(d, order[:, k - 1 : k], axis=1)[:, 0]
            votes = yt[order[:, :k]]
            pred = np.array([np.bincount(v, minlength=2).argmax() for v in votes])
            write_preds(out_path(f"knn_k{k}", variant), rows, ev, pred, -kth)


if __name__ == "__main__":
    main()
