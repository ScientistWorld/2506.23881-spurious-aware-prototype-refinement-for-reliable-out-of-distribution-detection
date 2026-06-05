#!/usr/bin/env bash
set -euo pipefail

cd /home/user
mkdir -p \
  outputs/sprod \
  outputs/sprod_hard \
  outputs/sprod_score_ablation \
  outputs/sprod_softmax \
  outputs/sprod_softmax_hard \
  outputs/sprod_softmax_score_ablation

python method/run_sprod.py \
  --data data/synthetic_spurious_embeddings.csv \
  --out outputs/sprod/predictions.csv

python method/run_sprod.py \
  --data data/synthetic_spurious_embeddings.csv \
  --out outputs/sprod_softmax/predictions.csv \
  --score-mode softmax

python method/run_sprod.py \
  --data tmp/synthetic_spurious_hard.csv \
  --out outputs/sprod_hard/predictions.csv

python method/run_sprod.py \
  --data tmp/synthetic_spurious_hard.csv \
  --out outputs/sprod_softmax_hard/predictions.csv \
  --score-mode softmax

python method/run_sprod.py \
  --data tmp/synthetic_spurious_score_ablation.csv \
  --out outputs/sprod_score_ablation/predictions.csv

python method/run_sprod.py \
  --data tmp/synthetic_spurious_score_ablation.csv \
  --out outputs/sprod_softmax_score_ablation/predictions.csv \
  --score-mode softmax
