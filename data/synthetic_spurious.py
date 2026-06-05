"""Controlled SP-OOD feature benchmark for SPROD.

This generator follows the paper's feature-decomposition view: every normalized
embedding contains class-core, spurious, and irrelevant components. The training
set has strong class-spurious correlation; SP-OOD samples retain known spurious
features while replacing class-core features with unseen-class cores.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-12)


def _make_basis(dim: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    raw = rng.normal(size=(5, dim))
    q, _ = np.linalg.qr(raw.T)
    return tuple(q[:, i] for i in range(5))


def _sample(
    core: np.ndarray,
    spur: np.ndarray,
    rng: np.random.Generator,
    n: int,
    core_strength: float,
    spur_strength: float,
    noise: float,
) -> np.ndarray:
    dim = core.shape[0]
    x = (
        core_strength * core[None, :]
        + spur_strength * spur[None, :]
        + rng.normal(scale=noise, size=(n, dim))
    )
    return _unit(x)


def generate(output: Path, seed: int = 13, dim: int = 32) -> None:
    rng = np.random.default_rng(seed)
    core0, core1, sp0, sp1, ood_core = _make_basis(dim, rng)
    rows: list[dict[str, object]] = []

    # Strong 90% spurious correlation. Minority samples are intentionally close
    # to the other class under the biased initial prototypes, which is the
    # signal SPROD uses to form subgroup prototypes.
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
    for split, label, spur, n, group in spec:
        feats = _sample(cores[label], spur, rng, n, 0.72, 0.86, 0.11)
        for feat in feats:
            rows.append(
                {
                    "split": split,
                    "label": label,
                    "group": group,
                    **{f"f{i}": float(feat[i]) for i in range(dim)},
                }
            )

    # Spurious OOD: known backgrounds/spurious cues without either ID core.
    for label, spur in [(2, sp0), (2, sp1)]:
        feats = _sample(ood_core, spur, rng, 600, 0.72, 0.86, 0.11)
        for feat in feats:
            rows.append(
                {
                    "split": "sp_ood",
                    "label": label,
                    "group": "spurious_ood",
                    **{f"f{i}": float(feat[i]) for i in range(dim)},
                }
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "label", "group"] + [f"f{i}" for i in range(dim)])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_spurious_embeddings.csv"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--dim", type=int, default=32)
    args = parser.parse_args()
    generate(args.output, args.seed, args.dim)


if __name__ == "__main__":
    main()
