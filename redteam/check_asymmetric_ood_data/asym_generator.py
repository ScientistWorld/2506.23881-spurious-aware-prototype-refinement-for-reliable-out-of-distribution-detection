"""Data check: the hard benchmark with an asymmetric SP-OOD core.

Replays data/synthetic_spurious.py's hard variant draw-for-draw (same seed,
same basis, same noise for every row), changing only the SP-OOD core
direction. The gym uses ood = unit(0.42 core0 + 0.42 core1 + 0.80 new), which
sits exactly between the two ID classes. Here the core keeps the same cosine
(0.4215) to its nearest ID core but is near only one class, as in the paper's
SP-OOD picture (an SP-OOD sample resembles one ID class):
    ood = 0.4215 core0 + sqrt(1 - 0.4215^2) new
All ID rows (train and id_test) come out byte-identical to the gym's file.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user/data")
import synthetic_spurious as g  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--check-against", type=Path, required=True)
    args = ap.parse_args()
    dim, seed = 32, 13
    rng = np.random.default_rng(seed)
    core0, core1, sp0, sp1, new = g._make_basis(dim, rng)
    sym = g._unit(0.42 * core0 + 0.42 * core1 + 0.80 * new)
    cos = float(sym @ core0)
    ood_core = cos * core0 + np.sqrt(1.0 - cos**2) * new
    cs, ss, nz = 0.68, 0.88, 0.16
    spec = [
        ("train", 0, sp0, 900, "majority"),
        ("train", 0, sp1, 100, "minority"),
        ("train", 1, sp1, 900, "majority"),
        ("train", 1, sp0, 100, "minority"),
        ("id_test", 0, sp0, 300, "majority"),
        ("id_test", 0, sp1, 300, "minority"),
        ("id_test", 1, sp1, 300, "majority"),
        ("id_test", 1, sp0, 300, "minority"),
    ]
    cores = {0: core0, 1: core1}
    rows = []
    for split, label, spur, n, group in spec:
        for feat in g._sample(cores[label], spur, rng, n, cs, ss, nz):
            rows.append({"split": split, "label": label, "group": group, **{f"f{i}": float(feat[i]) for i in range(dim)}})
    for label, spur in [(2, sp0), (2, sp1)]:
        for feat in g._sample(ood_core, spur, rng, 600, cs, ss, nz):
            rows.append({"split": "sp_ood", "label": label, "group": "spurious_ood", **{f"f{i}": float(feat[i]) for i in range(dim)}})

    with open(args.check_against, newline="") as f:
        gym = list(csv.DictReader(f))
    n_id = sum(1 for r in gym if r["split"] != "sp_ood")
    same = all(
        all(str(rows[j][k]) == gym[j][k] for k in gym[j])
        for j in range(n_id)
    )
    print(f"ood cos to core0={float(ood_core @ core0):.4f} core1={float(ood_core @ core1):.4f}; gym cos core0={cos:.4f}")
    print(f"ID rows identical to gym hard data: {same} ({n_id} rows)")
    assert same

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "label", "group"] + [f"f{i}" for i in range(dim)])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
