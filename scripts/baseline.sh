#!/usr/bin/env bash
set -euo pipefail

cd /home/user
python baseline/initial_prototype.py \
  --data data/synthetic_spurious_embeddings.csv \
  --out outputs/initial_prototype/predictions.csv
