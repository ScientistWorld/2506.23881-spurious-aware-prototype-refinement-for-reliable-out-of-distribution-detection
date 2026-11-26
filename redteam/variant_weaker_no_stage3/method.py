"""Weaker variant: SPROD with its Stage-3 refinement removed.

Stage 1 class prototypes -> Stage 2 correctly/misclassified group prototypes,
used directly for scoring (no reassignment/refit). The fully ablated version
(Stage 1 only) is the gym's own `initial_prototype` baseline.
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/lib")
from rtlib import DATA, EVAL_SPLITS, l2n, load, out_path, softmax_max, write_preds  # noqa: E402
from sprod import SprodModel, fit_initial  # noqa: E402


def fit_stage2(x, y) -> SprodModel:
    z = l2n(x)
    classes = np.array(sorted(set(y.tolist())))
    init_pred = fit_initial(z, y).predict(z)
    protos, labels = [], []
    for c in classes:
        for m in classes:
            members = z[(y == c) & (init_pred == m)]
            if len(members):
                protos.append(members.mean(axis=0))
                labels.append(int(c))
    return SprodModel(prototypes=np.stack(protos), prototype_labels=np.array(labels))


def main() -> None:
    for variant in ("default", "hard"):
        rows, x, y, split = load(DATA[variant])
        tr = split == "train"
        model = fit_stage2(x[tr], y[tr])
        ev = np.where(np.isin(split, EVAL_SPLITS))[0]
        pred = model.predict(x[ev])
        write_preds(out_path("sprod_nostage3", variant), rows, ev, pred, model.score(x[ev]))
        _, cd = model.class_distances(x[ev])
        write_preds(out_path("sprod_softmax_nostage3", variant), rows, ev, pred, softmax_max(cd))


if __name__ == "__main__":
    main()
