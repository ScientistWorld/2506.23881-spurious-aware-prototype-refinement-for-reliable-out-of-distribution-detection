"""Better variant: SPROD (unchanged algorithm) fit on 10x more ID training data.

The extra training rows are drawn from the same ID training distribution as the
gym's data (same basis vectors, strengths, noise and 90/10 group ratio), using
the visible generator code. Evaluation rows are untouched. Only ID training
data is added; the SP-OOD direction is never used.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/lib")
from rtlib import DATA, EVAL_SPLITS, GEN_PARAMS, l2n, load, out_path, rebuild_basis, softmax_max, write_preds  # noqa: E402
from sprod import fit_sprod  # noqa: E402
import synthetic_spurious as g  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--factor", type=int, default=10)
    args = ap.parse_args()
    core0, core1, sp0, sp1, _ = rebuild_basis()
    for variant in ("default", "hard"):
        cs, ss, nz = GEN_PARAMS[variant]
        rows, x, y, split = load(DATA[variant])
        tr = split == "train"
        # Guard: the rebuilt basis must match the data's ID group means.
        groups = np.array([r["group"] for r in rows])
        for lab, spur, grp in [(0, sp0, "majority"), (0, sp1, "minority"), (1, sp1, "majority"), (1, sp0, "minority")]:
            m = l2n(x[tr & (y == lab) & (groups == grp)]).mean(axis=0)
            target = cs * (core0 if lab == 0 else core1) + ss * spur
            cos = float(m @ target / np.linalg.norm(m) / np.linalg.norm(target))
            assert cos > 0.98, (variant, lab, grp, cos)
        rng = np.random.default_rng(1000 + args.seed)
        extra_x, extra_y = [], []
        k = args.factor - 1
        for lab, spur, n in [(0, sp0, 900), (0, sp1, 100), (1, sp1, 900), (1, sp0, 100)]:
            extra_x.append(g._sample(core0 if lab == 0 else core1, spur, rng, n * k, cs, ss, nz))
            extra_y.append(np.full(n * k, lab))
        xt = np.concatenate([x[tr]] + extra_x)
        yt = np.concatenate([y[tr]] + extra_y)
        model = fit_sprod(xt, yt)
        ev = np.where(np.isin(split, EVAL_SPLITS))[0]
        pred = model.predict(x[ev])
        tag = f"more{args.factor}x_s{args.seed}"
        write_preds(out_path(f"sprod_{tag}", variant), rows, ev, pred, model.score(x[ev]))
        _, cd = model.class_distances(x[ev])
        write_preds(out_path(f"sprod_softmax_{tag}", variant), rows, ev, pred, softmax_max(cd))
        print(variant, "train rows", len(yt), "prototypes", len(model.prototype_labels))


if __name__ == "__main__":
    main()
