"""Weaker variant: unchanged SPROD fit on a small random subset of training rows.

Per class, keep a random fraction of the training rows (group labels are not
used, so the 90/10 spurious ratio is preserved only in expectation).
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/lib")
from rtlib import DATA, EVAL_SPLITS, load, out_path, softmax_max, write_preds  # noqa: E402
from sprod import fit_sprod  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--frac", type=float, required=True)
    args = ap.parse_args()
    for variant in ("default", "hard"):
        rows, x, y, split = load(DATA[variant])
        tr = np.where(split == "train")[0]
        rng = np.random.default_rng(args.seed)
        keep = np.concatenate(
            [rng.choice(tr[y[tr] == c], size=max(2, int(round(args.frac * int((y[tr] == c).sum())))), replace=False) for c in np.unique(y[tr])]
        )
        model = fit_sprod(x[keep], y[keep])
        ev = np.where(np.isin(split, EVAL_SPLITS))[0]
        pred = model.predict(x[ev])
        tag = f"frac{round(args.frac * 100)}_s{args.seed}"
        write_preds(out_path(f"sprod_{tag}", variant), rows, ev, pred, model.score(x[ev]))
        _, cd = model.class_distances(x[ev])
        write_preds(out_path(f"sprod_softmax_{tag}", variant), rows, ev, pred, softmax_max(cd))
        print(variant, tag, "train rows", len(keep), "prototypes", len(model.prototype_labels))


if __name__ == "__main__":
    main()
