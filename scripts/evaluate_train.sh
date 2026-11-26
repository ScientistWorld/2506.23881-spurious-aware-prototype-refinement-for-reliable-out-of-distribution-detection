#!/usr/bin/env bash
# Development scoring: runs every predictor in predictors/*.sh on the public
# development data and writes scoring/scores_train.json (no arguments).
set -euo pipefail
cd /home/user
python eval/train/evaluate.py
