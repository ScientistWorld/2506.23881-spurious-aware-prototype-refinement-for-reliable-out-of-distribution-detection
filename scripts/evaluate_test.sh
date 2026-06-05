#!/usr/bin/env bash
set -euo pipefail

cd /home/user

python eval/test/evaluate.py \
  --outputs-root outputs \
  --train-scores scoring/scores_train.json \
  --out scoring/scores_test.json
