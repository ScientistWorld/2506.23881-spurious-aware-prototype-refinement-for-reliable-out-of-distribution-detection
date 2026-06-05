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


def _make_basis(dim: int, rng: np.random.Generator, n: int = 5) -> tuple[np.ndarray, ...]:
    raw = rng.normal(size=(n, dim))
    q, _ = np.linalg.qr(raw.T)
    return tuple(q[:, i] for i in range(n))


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


def generate(output: Path, seed: int = 13, dim: int = 32, variant: str = "default") -> None:
    rng = np.random.default_rng(seed)
    basis = _make_basis(dim, rng, n=6)
    core0, core1, sp0, sp1, ood_core, ood_far = basis
    if variant == "default":
        core_strength = 0.72
        spur_strength = 0.86
        noise = 0.11
    elif variant == "hard":
        # Harder SP-OOD: the unseen core partially overlaps ID cores and
        # all samples have more irrelevant noise, while the train/test split
        # and spurious-correlation structure stay fixed.
        ood_core = _unit(0.42 * core0 + 0.42 * core1 + 0.80 * ood_core)
        core_strength = 0.68
        spur_strength = 0.88
        noise = 0.16
    elif variant == "score_ablation":
        # Scoring-mechanism ablation from Section 3.2 / Figure 5: OOD samples
        # are far from every ID class in absolute distance but slightly closer
        # to one class than the other. Distance scoring detects the large
        # absolute distance; softmax over negative class distances can still
        # assign high relative confidence.
        core_strength = 1.0
        spur_strength = 0.18
        noise = 0.08
        ood_core = _unit(1.35 * ood_far + 0.22 * core0 - 0.22 * core1 + 0.18 * sp0)
    else:
        raise ValueError(f"unknown variant: {variant}")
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
        feats = _sample(cores[label], spur, rng, n, core_strength, spur_strength, noise)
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
        if variant == "score_ablation":
            feats = _sample(ood_core, spur, rng, 600, 1.0, 0.05, noise)
        else:
            feats = _sample(ood_core, spur, rng, 600, core_strength, spur_strength, noise)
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
    parser.add_argument("--variant", choices=["default", "hard", "score_ablation"], default="default")
    args = parser.parse_args()
    generate(args.output, args.seed, args.dim, args.variant)


if __name__ == "__main__":
    main()
