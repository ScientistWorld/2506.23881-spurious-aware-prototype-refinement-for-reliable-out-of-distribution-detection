#!/usr/bin/env bash
set -euo pipefail

cd /home/user
mkdir -p tmp outputs/initial_prototype_hard outputs/sprod_hard

python data/synthetic_spurious.py \
  --variant hard \
  --output tmp/synthetic_spurious_hard.csv

python baseline/initial_prototype.py \
  --data tmp/synthetic_spurious_hard.csv \
  --out outputs/initial_prototype_hard/predictions.csv

python method/run_sprod.py \
  --data tmp/synthetic_spurious_hard.csv \
  --out outputs/sprod_hard/predictions.csv

python eval/evaluate_predictions.py \
  --inputs outputs/sprod_hard/predictions.csv outputs/initial_prototype_hard/predictions.csv \
  --methods sprod initial_prototype \
  --experiments synthetic_spurious_ood_hard synthetic_spurious_ood_hard \
  --out tmp/hard_scores.json
