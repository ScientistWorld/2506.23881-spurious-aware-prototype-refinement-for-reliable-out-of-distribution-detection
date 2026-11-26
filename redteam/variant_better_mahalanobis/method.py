"""Better-candidate variant: SPROD's refined group prototypes + Mahalanobis distance.

Same three SPROD stages. Training rows are assigned to the nearest refined
prototype of their own class (the Stage-3 grouping); a pooled within-group
covariance is estimated from the normalised training embeddings (shrunk toward
a scaled identity), and the OOD score is the negative minimum Mahalanobis
distance to any group prototype. Training data only.

  sprod_maha        : -min_g Mahalanobis^2(z, p_g)
  sprod_maha_margin : |m_1 - m_0| between per-class minimum Mahalanobis
                      distances (ranking-equivalent to a two-class softmax
                      over -distances, without float saturation)
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/lib")
from rtlib import DATA, EVAL_SPLITS, l2n, load, out_path, write_preds  # noqa: E402
from sprod import fit_sprod  # noqa: E402


def main() -> None:
    for variant in ("default", "hard"):
        rows, x, y, split = load(DATA[variant])
        tr = split == "train"
        model = fit_sprod(x[tr], y[tr])
        P, L = model.prototypes, model.prototype_labels
        zt, yt = l2n(x[tr]), y[tr]
        d = ((zt[:, None, :] - P[None]) ** 2).sum(-1)
        d[L[None, :] != yt[:, None]] = np.inf  # own-class prototypes only
        resid = zt - P[d.argmin(axis=1)]
        cov = resid.T @ resid / (len(zt) - len(P))
        cov = 0.9 * cov + 0.1 * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
        prec = np.linalg.inv(cov)

        ev = np.where(np.isin(split, EVAL_SPLITS))[0]
        ze = l2n(x[ev])
        diff = ze[:, None, :] - P[None]
        m = np.einsum("npd,de,npe->np", diff, prec, diff)
        classes = np.array(sorted(set(L.tolist())))
        per_class = np.stack([m[:, L == c].min(axis=1) for c in classes], axis=1)
        pred = classes[per_class.argmin(axis=1)]
        write_preds(out_path("sprod_maha", variant), rows, ev, pred, -m.min(axis=1))
        write_preds(out_path("sprod_maha_margin", variant), rows, ev, pred, np.abs(per_class[:, 1] - per_class[:, 0]))


if __name__ == "__main__":
    main()
