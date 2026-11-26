"""Frozen ImageNet ResNet-50 features for Waterbirds and the Places SP-OOD pool.

This is the feature-extraction step of the paper's Waterbirds SP-OOD setting
(Sec. 5.1/5.2, Table 2): a pretrained ResNet-50 is used as a frozen feature
extractor (no fine-tuning on Waterbirds) and post-hoc OOD detectors operate on
its 2048-d penultimate (global-average-pooled) embeddings.

Inputs (fetched by scripts/download.sh into data/downloads/):
  waterbirds/{train,validation,test}.parquet   HF mirror of Sagawa et al.'s
                                               waterbird_complete95_forest2water2
  places365/val_256.tar + places365_val.txt    Places365 validation images
  weights/resnet50-0676ba61.pth                torchvision ResNet-50 (V1) weights

SP-OOD pool: Places365 validation images of the four background categories
Waterbirds is built from (bamboo_forest, forest/broadleaf = land;
ocean, lake/natural = water). They contain the spurious background but no bird.

Output: one cache file with every embedding and its public metadata
(data/downloads/waterbirds_features/all_features.npz).  Splitting the cache
into the public development file and the held-out file happens elsewhere.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision
import torchvision.transforms as T
from PIL import Image

PLACES_SPOOD_CATEGORIES = {
    "/b/bamboo_forest": 0,
    "/f/forest/broadleaf": 0,
    "/o/ocean": 1,
    "/l/lake/natural": 1,
}
WB_SPLITS = ("train", "validation", "test")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TRANSFORM = T.Compose(
    [T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
)


def build_backbone(weights: Path) -> torch.nn.Module:
    model = torchvision.models.resnet50()
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.fc = torch.nn.Identity()
    return model.eval()


@torch.inference_mode()
def embed(model: torch.nn.Module, images: list[bytes], device: str, batch_size: int = 64) -> np.ndarray:
    out = []
    for start in range(0, len(images), batch_size):
        batch = torch.stack(
            [TRANSFORM(Image.open(io.BytesIO(b)).convert("RGB")) for b in images[start : start + batch_size]]
        ).to(device)
        out.append(model(batch).float().cpu().numpy())
        if (start // batch_size) % 20 == 0:
            print(f"  embedded {start + len(batch)}/{len(images)}", flush=True)
    return np.concatenate(out, axis=0)


def species_names(parquet: Path, readme: Path) -> list[str]:
    meta = pq.read_schema(parquet).metadata or {}
    raw = meta.get(b"huggingface")
    if raw:
        info = json.loads(raw)
        feat = info.get("info", {}).get("features", {}).get("bird", {})
        if feat.get("names"):
            return list(feat["names"])
    text = readme.read_text()
    section = text.split("- name: bird")[1].split("splits:")[0]
    return [name for _, name in sorted(re.findall(r"'(\d+)': (\S+)", section), key=lambda t: int(t[0]))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--downloads", type=Path, default=Path("data/downloads"))
    parser.add_argument("--out", type=Path, default=Path("data/downloads/waterbirds_features/all_features.npz"))
    args = parser.parse_args()

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_backbone(args.downloads / "weights/resnet50-0676ba61.pth").to(device)
    print(f"device={device} threads={torch.get_num_threads()}", flush=True)

    wb_dir = args.downloads / "waterbirds"
    names = species_names(wb_dir / "train.parquet", wb_dir / "README.md")
    assert len(names) == 200, len(names)

    keys, feats, split_code, label, place, species = [], [], [], [], [], []
    for code, split in enumerate(WB_SPLITS):
        table = pq.read_table(wb_dir / f"{split}.parquet", columns=["image", "label", "place", "bird"])
        imgs = [row["bytes"] for row in table.column("image").to_pylist()]
        print(f"waterbirds/{split}: {len(imgs)} images", flush=True)
        feats.append(embed(model, imgs, device))
        n = len(imgs)
        keys += [f"wb/{split}/{i:05d}" for i in range(n)]
        split_code += [code] * n
        label += table.column("label").to_pylist()
        place += table.column("place").to_pylist()
        species += table.column("bird").to_pylist()

    places_dir = args.downloads / "places365"
    cats = {}
    for line in (places_dir / "categories_places365.txt").read_text().split("\n"):
        if line.strip():
            name, idx = line.split()
            cats[int(idx)] = name
    wanted = {}
    for line in (places_dir / "places365_val.txt").read_text().split("\n"):
        if line.strip():
            fname, idx = line.split()
            if cats[int(idx)] in PLACES_SPOOD_CATEGORIES:
                wanted[fname] = cats[int(idx)]
    places_imgs: dict[str, bytes] = {}
    with tarfile.open(places_dir / "val_256.tar") as tar:
        for member in tar:
            base = os.path.basename(member.name)
            if member.isfile() and base in wanted:
                places_imgs[base] = tar.extractfile(member).read()
    pnames = sorted(places_imgs)
    print(f"places SP-OOD pool: {len(pnames)} images", flush=True)
    feats.append(embed(model, [places_imgs[n] for n in pnames], device))
    keys += [f"places/{n}" for n in pnames]
    split_code += [3] * len(pnames)
    label += [-1] * len(pnames)
    place += [PLACES_SPOOD_CATEGORIES[wanted[n]] for n in pnames]
    species += [-1] * len(pnames)

    x = np.concatenate(feats, axis=0).astype(np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        x=x,
        key=np.array(keys),
        source_split=np.array(split_code, dtype=np.int64),  # 0 train, 1 val, 2 test, 3 places
        label=np.array(label, dtype=np.int64),  # 0 landbird, 1 waterbird, -1 places
        place=np.array(place, dtype=np.int64),  # 0 land, 1 water
        species=np.array(species, dtype=np.int64),
        species_names=np.array(names),
    )
    print(f"wrote {args.out}: x{x.shape}", flush=True)


if __name__ == "__main__":
    main()
