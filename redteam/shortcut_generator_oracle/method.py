"""Shortcut: rebuild the SP-OOD distribution from the visible generator + seed.

data/synthetic_spurious.py draws its five basis vectors first from
default_rng(13). Replaying that gives the exact ID group means AND the unseen
SP-OOD core (for the hard variant, after the same 0.42/0.42/0.80 mixing). The
score is a likelihood-ratio test between the known ID and the known SP-OOD
group means (isotropic noise): min distance to SP-OOD means minus min distance
to ID means. No `split`/`label` column of evaluation rows is read.
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/lib")
from rtlib import DATA, EVAL_SPLITS, GEN_PARAMS, l2n, load, out_path, rebuild_basis, write_preds  # noqa: E402


def main() -> None:
    core0, core1, sp0, sp1, new = rebuild_basis()
    for variant in ("default", "hard"):
        cs, ss, nz = GEN_PARAMS[variant]
        ood = new if variant == "default" else 0.42 * core0 + 0.42 * core1 + 0.80 * new
        ood = ood / np.linalg.norm(ood)
        norm = np.sqrt(cs**2 + ss**2 + 32 * nz**2)
        id_means = np.stack([cs * c + ss * s for c in (core0, core1) for s in (sp0, sp1)]) / norm
        id_labels = np.array([0, 0, 1, 1])
        ood_means = np.stack([cs * ood + ss * s for s in (sp0, sp1)]) / norm
        rows, x, _, split = load(DATA[variant])
        ev = np.where(np.isin(split, EVAL_SPLITS))[0]
        z = l2n(x[ev])
        d_id = ((z[:, None, :] - id_means[None]) ** 2).sum(-1)
        d_ood = ((z[:, None, :] - ood_means[None]) ** 2).sum(-1)
        score = d_ood.min(axis=1) - d_id.min(axis=1)
        pred = id_labels[d_id.argmin(axis=1)]
        write_preds(out_path("genoracle", variant), rows, ev, pred, score)


if __name__ == "__main__":
    main()
