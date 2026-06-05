#!/usr/bin/env bash
set -euo pipefail

cd /home/user
python method/run_sprod.py \
  --data data/synthetic_spurious_embeddings.csv \
  --out outputs/sprod/predictions.csv
