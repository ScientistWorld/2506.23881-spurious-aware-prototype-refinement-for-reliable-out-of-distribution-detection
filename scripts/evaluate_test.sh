#!/usr/bin/env bash
# Hidden test: runs every predictor in predictors/*.sh on held-out inputs that
# only eval/test/ holds and writes scoring/scores_test.json (no arguments).
set -euo pipefail
cd /home/user
python eval/test/evaluate.py
