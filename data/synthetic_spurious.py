"""Controlled SP-OOD feature benchmark (Waterbirds-like, feature space).

Follows the feature decomposition of the paper's Appendix A: every embedding is
a class-core component + a spurious component + isotropic irrelevant noise.

* Two ID classes and two spurious attributes. In training, 90% of each class
  carries "its" spurious attribute (majority group) and 10% the other one
  (minority group); classes are imbalanced 2:1, like Waterbirds.
* Held-out ID data has both spurious attributes equally often per class.
* SP-OOD samples come from two unseen classes. Each carries a known spurious
  attribute and an unseen core that partially resembles ONE ID class core
  (cosine `ood_rho`), i.e. a near-OOD object on a familiar background.
* Each instance draws its own random orthonormal basis and jitters the noise
  level, OOD similarity and spurious correlation, so an instance cannot be
  reproduced without its seed.

`make_instance(seed)` returns the training embeddings/labels and the
held-out evaluation embeddings with their ground truth (for development use;
an evaluator must only hand the method `train_x`, `train_y` and `eval_x`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

DEFAULT_CONFIG = {
    "dim": 64,
    "core": 0.70,
    "spur": 0.85,
    "noise": 0.16,
    "ood_rho": 0.45,
    "amp_jitter": 0.15,
    "corr": 0.90,
    "train_class_sizes": (2000, 1000),
    "eval_id_per_group": 250,
    "eval_ood_per_group": 125,
}


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-12)


def make_instance(seed: int, **overrides) -> dict[str, np.ndarray]:
    cfg = {**DEFAULT_CONFIG, **overrides}
    rng = np.random.default_rng(seed)
    dim = int(cfg["dim"])
    noise = float(cfg["noise"]) * rng.uniform(0.9, 1.1)
    rho = float(np.clip(cfg["ood_rho"] + rng.uniform(-0.05, 0.05), 0.0, 0.95))
    corr = float(np.clip(cfg["corr"] + rng.uniform(-0.02, 0.02), 0.5, 0.99))
    q, _ = np.linalg.qr(rng.normal(size=(dim, 6)))
    core = [q[:, 0], q[:, 1]]
    spur = [q[:, 2], q[:, 3]]
    ood_core = [_unit(rho * core[k] + np.sqrt(1.0 - rho**2) * q[:, 4 + k]) for k in (0, 1)]

    def sample(core_vec: np.ndarray, spur_vec: np.ndarray, n: int) -> np.ndarray:
        a = cfg["core"] * (1.0 + cfg["amp_jitter"] * rng.normal(size=(n, 1)))
        b = cfg["spur"] * (1.0 + cfg["amp_jitter"] * rng.normal(size=(n, 1)))
        return a * core_vec[None, :] + b * spur_vec[None, :] + noise * rng.normal(size=(n, dim))

    train_x, train_y = [], []
    for c, n_c in enumerate(cfg["train_class_sizes"]):
        n_maj = int(round(corr * n_c))
        for s, n in ((c, n_maj), (1 - c, n_c - n_maj)):
            train_x.append(sample(core[c], spur[s], n))
            train_y.append(np.full(n, c))

    eval_x, is_id, label, minority = [], [], [], []
    n_id, n_ood = int(cfg["eval_id_per_group"]), int(cfg["eval_ood_per_group"])
    for c in (0, 1):
        for s in (0, 1):
            eval_x.append(sample(core[c], spur[s], n_id))
            is_id.append(np.ones(n_id, dtype=np.int64))
            label.append(np.full(n_id, c))
            minority.append(np.full(n_id, int(s != c)))
    for k in (0, 1):
        for s in (0, 1):
            eval_x.append(sample(ood_core[k], spur[s], n_ood))
            is_id.append(np.zeros(n_ood, dtype=np.int64))
            label.append(np.full(n_ood, -1))
            minority.append(np.zeros(n_ood, dtype=np.int64))

    return {
        "train_x": np.concatenate(train_x).astype(np.float32),
        "train_y": np.concatenate(train_y).astype(np.int64),
        "eval_x": np.concatenate(eval_x).astype(np.float32),
        "eval_is_id": np.concatenate(is_id),
        "eval_label": np.concatenate(label).astype(np.int64),
        "eval_minority": np.concatenate(minority),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Write one development instance to an .npz file.")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **make_instance(args.seed))


if __name__ == "__main__":
    main()
