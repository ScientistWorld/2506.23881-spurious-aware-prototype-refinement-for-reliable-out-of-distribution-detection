#!/usr/bin/env bash
set -euo pipefail

cd /home/user
mkdir -p outputs/initial_prototype outputs/initial_prototype_hard outputs/initial_prototype_score_ablation

python baseline/initial_prototype.py \
  --data data/synthetic_spurious_embeddings.csv \
  --out outputs/initial_prototype/predictions.csv

python baseline/initial_prototype.py \
  --data tmp/synthetic_spurious_hard.csv \
  --out outputs/initial_prototype_hard/predictions.csv

python baseline/initial_prototype.py \
  --data tmp/synthetic_spurious_score_ablation.csv \
  --out outputs/initial_prototype_score_ablation/predictions.csv
