#!/usr/bin/env bash
# Fetch every public input of the Waterbirds feature pipeline into
# data/downloads/ (~1.1 GB). Idempotent: files already present are kept.
#   - Waterbirds (Sagawa et al.; HF mirror grodino/waterbirds, pinned revision)
#   - Places365 validation images + file lists (SP-OOD backgrounds)
#   - torchvision ImageNet ResNet-50 (V1) weights
# The extracted features are committed (data/waterbirds/features_public.npz), so
# these files are only needed to rebuild them with scripts/build_features.sh.
# The synthetic benchmark needs no downloads (data/synthetic_spurious.py).
set -euo pipefail
cd /home/user
D=data/downloads
mkdir -p "$D/waterbirds" "$D/places365" "$D/weights"

fetch() {
  local url=$1 out=$2
  if [ ! -s "$out" ]; then
    curl -fL --retry 3 -o "$out.part" "$url"
    mv "$out.part" "$out"
  fi
}

HF=https://huggingface.co/datasets/grodino/waterbirds/resolve/e9856c710d0da2e4029d116cdd9d5fce7cc2bc80
for split in train validation test; do
  fetch "$HF/data/$split-00000-of-00001.parquet" "$D/waterbirds/$split.parquet"
done
fetch "$HF/README.md" "$D/waterbirds/README.md"
fetch http://data.csail.mit.edu/places/places365/val_256.tar "$D/places365/val_256.tar"
fetch http://data.csail.mit.edu/places/places365/filelist_places365-standard.tar \
  "$D/places365/filelist_places365-standard.tar"
if [ ! -s "$D/places365/places365_val.txt" ] || [ ! -s "$D/places365/categories_places365.txt" ]; then
  tar -xf "$D/places365/filelist_places365-standard.tar" -C "$D/places365" \
    places365_val.txt categories_places365.txt
fi
fetch https://download.pytorch.org/models/resnet50-0676ba61.pth "$D/weights/resnet50-0676ba61.pth"

sha256sum -c <<SUMS
575b462a17ae00e6a03b4f1833e3a5952e28492e278d3246186586c27a46367a  $D/waterbirds/train.parquet
9ab73e8625fb5856e132ecbbe509f20829e5d59a9bd087b6cda86f5c478350fb  $D/waterbirds/validation.parquet
fdb8696ce4db78c0ad48dd0120aaae40ce4330416d37fc41c9ea57faadc007f7  $D/waterbirds/test.parquet
24b4e639ef12a0012af525bc4cb443e4ab4aaea8369a1fb009b70e4a4aad5d48  $D/places365/val_256.tar
0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a  $D/weights/resnet50-0676ba61.pth
SUMS
