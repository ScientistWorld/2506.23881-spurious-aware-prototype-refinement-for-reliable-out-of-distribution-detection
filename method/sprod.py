"""SPROD prototype refinement from Zohrabi et al. (2025)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)


@dataclass
class SprodModel:
    prototypes: np.ndarray
    prototype_labels: np.ndarray
    prototype_groups: list[dict[str, int | str | None]] | None = None

    def distances(self, features: np.ndarray) -> np.ndarray:
        z = l2_normalize(features)
        return np.linalg.norm(z[:, None, :] - self.prototypes[None, :, :], axis=2)

    def class_distances(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        distances = self.distances(features)
        classes = np.array(sorted(set(self.prototype_labels.tolist())))
        per_class = np.stack(
            [distances[:, self.prototype_labels == c].min(axis=1) for c in classes],
            axis=1,
        )
        return classes, per_class

    def score(self, features: np.ndarray) -> np.ndarray:
        # Higher score means more ID-like, matching OOD convention in eval.
        return -self.distances(features).min(axis=1)

    def softmax_score(self, features: np.ndarray) -> np.ndarray:
        """Discriminative SPROD score from the paper's scoring ablation.

        The refined prototypes are unchanged; only the OOD score changes from
        nearest-prototype distance to maximum softmax probability over negative
        distances.
        """

        _, class_distances = self.class_distances(features)
        logits = -class_distances
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs = probs / probs.sum(axis=1, keepdims=True).clip(min=1e-12)
        return probs.max(axis=1)

    def predict(self, features: np.ndarray) -> np.ndarray:
        nearest = self.distances(features).argmin(axis=1)
        return self.prototype_labels[nearest]


def _mean_or_none(features: np.ndarray) -> np.ndarray | None:
    if len(features) == 0:
        return None
    return features.mean(axis=0)


def fit_initial(features: np.ndarray, labels: np.ndarray) -> SprodModel:
    z = l2_normalize(features)
    classes = np.array(sorted(set(labels.tolist())))
    prototypes = np.stack([z[labels == c].mean(axis=0) for c in classes])
    groups = [{"true_class": int(c), "group_type": "class", "confused_as": None} for c in classes]
    return SprodModel(prototypes=prototypes, prototype_labels=classes, prototype_groups=groups)


def fit_sprod(features: np.ndarray, labels: np.ndarray) -> SprodModel:
    """Fit full three-stage SPROD.

    Stage 1 builds class prototypes. Stage 2 partitions each class into samples
    correctly classified by those prototypes and samples misclassified as each
    other class. Stage 3 reassigns all class samples to the nearest of their
    class-specific group prototypes and refits those group prototypes once.
    """

    z = l2_normalize(features)
    classes = np.array(sorted(set(labels.tolist())))

    stage1 = fit_initial(z, labels)
    initial_pred = stage1.predict(z)

    stage2_proto: dict[int, list[tuple[np.ndarray, dict[str, int | str | None]]]] = {}
    for c in classes:
        class_z = z[labels == c]
        class_pred = initial_pred[labels == c]
        group_protos: list[tuple[np.ndarray, dict[str, int | str | None]]] = []

        corr = _mean_or_none(class_z[class_pred == c])
        if corr is not None:
            group_protos.append(
                (corr, {"true_class": int(c), "group_type": "majority_seed", "confused_as": int(c)})
            )
        for m in classes:
            if m == c:
                continue
            misc = _mean_or_none(class_z[class_pred == m])
            if misc is not None:
                group_protos.append(
                    (misc, {"true_class": int(c), "group_type": "minority_seed", "confused_as": int(m)})
                )

        if not group_protos:
            group_protos.append(
                (
                    class_z.mean(axis=0),
                    {"true_class": int(c), "group_type": "fallback_seed", "confused_as": None},
                )
            )
        stage2_proto[int(c)] = group_protos

    refined_protos: list[np.ndarray] = []
    refined_labels: list[int] = []
    refined_groups: list[dict[str, int | str | None]] = []
    for c in classes:
        class_z = z[labels == c]
        seed_records = stage2_proto[int(c)]
        seeds = np.stack([proto for proto, _ in seed_records])
        assign = np.linalg.norm(class_z[:, None, :] - seeds[None, :, :], axis=2).argmin(axis=1)
        for j, (_, seed_meta) in enumerate(seed_records):
            members = class_z[assign == j]
            if len(members) == 0:
                continue
            proto = members.mean(axis=0)
            refined_protos.append(proto)
            refined_labels.append(int(c))
            group_type = "majority" if seed_meta["group_type"] == "majority_seed" else "minority"
            refined_groups.append({**seed_meta, "group_type": group_type, "num_members": int(len(members))})

    return SprodModel(
        prototypes=np.stack(refined_protos),
        prototype_labels=np.array(refined_labels),
        prototype_groups=refined_groups,
    )
