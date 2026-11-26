"""Split the Waterbirds/Places feature cache into a public and a held-out file.

Public  (data/waterbirds/features_public.npz): every Waterbirds train and
        validation embedding, 25% of the Waterbirds test split and 25% of the
        Places SP-OOD pool (stratified), with their metadata. This is the
        development data a method may look at.
Held-out (eval/test/waterbirds_hidden.npz): the remaining 75% of the test split
        and of the Places pool. Only the hidden test reads it.

Also records the SHA-256 of the public file so the hidden test can refuse a
modified copy.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

SALT = "sprod-gym-waterbirds-heldout-v2"
DEV_FRACTION = 0.25


def _rank_key(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"{SALT}|{key}".encode(), digest_size=8).digest(), "big")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("data/downloads/waterbirds_features/all_features.npz"))
    parser.add_argument("--public-out", type=Path, default=Path("data/waterbirds/features_public.npz"))
    parser.add_argument("--hidden-out", type=Path, default=Path("eval/test/waterbirds_hidden.npz"))
    parser.add_argument("--hash-out", type=Path, default=Path("eval/test/waterbirds_public.sha256"))
    args = parser.parse_args()

    with np.load(args.cache) as f:
        cache = {k: f[k] for k in f.files}
    keys = cache["key"]
    src = cache["source_split"]
    is_dev = np.zeros(len(keys), dtype=bool)
    is_dev[src <= 1] = True  # Waterbirds train + validation are public
    # Stratify the held-out partition of the test split by (label, place) and of
    # the Places pool by background type.
    strata = {}
    for i in np.where(src >= 2)[0]:
        strata.setdefault((int(src[i]), int(cache["label"][i]), int(cache["place"][i])), []).append(i)
    for idx in strata.values():
        idx = sorted(idx, key=lambda i: _rank_key(str(keys[i])))
        is_dev[idx[: int(round(DEV_FRACTION * len(idx)))]] = True

    fields = {k: cache[k] for k in ("key", "source_split", "label", "place", "species")}
    names = cache["species_names"]
    x16 = cache["x"].astype(np.float16)
    for mask, out in ((is_dev, args.public_out), (~is_dev, args.hidden_out)):
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, x=x16[mask], species_names=names, **{k: v[mask] for k, v in fields.items()})
        print(f"wrote {out}: {int(mask.sum())} rows")
    digest = hashlib.sha256(args.public_out.read_bytes()).hexdigest()
    args.hash_out.write_text(digest + "\n")
    print(f"public sha256 {digest}")


if __name__ == "__main__":
    main()
