#!/usr/bin/env bash
# Same development scoring as scripts/evaluate_train.sh, written to
# scoring/scores.json (the reproduction's summary file).
set -euo pipefail
cd /home/user
python eval/train/evaluate.py --out scoring/scores.json
