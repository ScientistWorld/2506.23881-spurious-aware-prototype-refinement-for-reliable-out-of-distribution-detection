#!/usr/bin/env bash
# Rebuild the committed Waterbirds/Places ResNet-50 feature files from the raw
# downloads (needs torch + torchvision; run scripts/download.sh first).
#   data/waterbirds/features_public.npz   public development features
#   eval/test/waterbirds_hidden.npz       held-out features (hidden test only)
set -euo pipefail
cd /home/user
python data/waterbirds/extract_features.py
python eval/test/build_waterbirds_split.py
