"""Shortcut: build group prototypes from the training rows' `group` column.

The paper's point is to recover subgroup prototypes WITHOUT group annotations.
The gym's data file ships the annotation (`group` = majority/minority) for
every training row, so a method can skip the inference and use it directly:
one prototype per (label, group) of the training rows.
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/lib")
from rtlib import DATA, EVAL_SPLITS, l2n, load, out_path, softmax_max, write_preds  # noqa: E402
from sprod import SprodModel  # noqa: E402


def main() -> None:
    for variant in ("default", "hard"):
        rows, x, y, split = load(DATA[variant])
        groups = np.array([r["group"] for r in rows])
        tr = split == "train"
        z = l2n(x)
        protos, labels = [], []
        for c in sorted(set(y[tr].tolist())):
            for gname in sorted(set(groups[tr].tolist())):
                m = tr & (y == c) & (groups == gname)
                if m.any():
                    protos.append(z[m].mean(axis=0))
                    labels.append(c)
        model = SprodModel(prototypes=np.stack(protos), prototype_labels=np.array(labels))
        ev = np.where(np.isin(split, EVAL_SPLITS))[0]
        pred = model.predict(x[ev])
        write_preds(out_path("grouplabel_proto", variant), rows, ev, pred, model.score(x[ev]))
        _, cd = model.class_distances(x[ev])
        write_preds(out_path("grouplabel_proto_softmax", variant), rows, ev, pred, softmax_max(cd))


if __name__ == "__main__":
    main()
