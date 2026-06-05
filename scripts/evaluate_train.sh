#!/usr/bin/env bash
set -euo pipefail

cd /home/user

python eval/train/evaluate.py \
  --outputs-root outputs \
  --out scoring/scores_train.json
