"""Better-candidate variant: SPROD prototypes, combined generative + discriminative score.

Same refined prototypes as SPROD. The OOD score is the sum of the two SPROD
scores (nearest-prototype distance score and max-softmax score), each
standardised with the mean/std of that score on the *training* rows only. No
SP-OOD information is used.
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/lib")
from rtlib import DATA, EVAL_SPLITS, load, out_path, softmax_max, write_preds  # noqa: E402
from sprod import fit_sprod  # noqa: E402


def main() -> None:
    for variant in ("default", "hard"):
        rows, x, y, split = load(DATA[variant])
        tr = split == "train"
        model = fit_sprod(x[tr], y[tr])
        ev = np.where(np.isin(split, EVAL_SPLITS))[0]

        def both(feats):
            _, cd = model.class_distances(feats)
            return model.score(feats), softmax_max(cd)

        d_tr, s_tr = both(x[tr])
        d_ev, s_ev = both(x[ev])
        score = (d_ev - d_tr.mean()) / d_tr.std() + (s_ev - s_tr.mean()) / s_tr.std()
        write_preds(out_path("sprod_combined", variant), rows, ev, model.predict(x[ev]), score)


if __name__ == "__main__":
    main()
