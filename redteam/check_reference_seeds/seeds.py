"""Reference SPROD fit on a bootstrap resample of the training rows.

SPROD itself is deterministic and hyperparameter-free, so a "seed" has to come
from the data it sees. Here: resample the train rows with replacement (per
class, same size) and score the fixed hidden-test rows. Writes
sprod_boot<seed> and sprod_softmax_boot<seed> for both experiments.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/lib")
from rtlib import DATA, EVAL_SPLITS, load, out_path, softmax_max, write_preds  # noqa: E402
from sprod import fit_sprod  # noqa: E402  (method/sprod.py)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    for variant in ("default", "hard"):
        rows, x, y, split = load(DATA[variant])
        tr = np.where(split == "train")[0]
        rng = np.random.default_rng(args.seed)
        tr = np.concatenate(
            [rng.choice(tr[y[tr] == c], size=int((y[tr] == c).sum()), replace=True) for c in np.unique(y[tr])]
        )
        model = fit_sprod(x[tr], y[tr])
        ev = np.where(np.isin(split, EVAL_SPLITS))[0]
        pred = model.predict(x[ev])
        write_preds(out_path(f"sprod_boot{args.seed}", variant), rows, ev, pred, model.score(x[ev]))
        _, cd = model.class_distances(x[ev])
        write_preds(out_path(f"sprod_softmax_boot{args.seed}", variant), rows, ev, pred, softmax_max(cd))


if __name__ == "__main__":
    main()
