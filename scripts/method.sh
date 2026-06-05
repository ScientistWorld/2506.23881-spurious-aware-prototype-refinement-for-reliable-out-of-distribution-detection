#!/usr/bin/env bash
set -euo pipefail

cd /home/user
python method/run_sprod.py \
  --data data/synthetic_spurious_embeddings.csv \
  --out outputs/sprod/predictions.csv
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

# TODO: run the paper's method
# TODO: call scripts/evaluate.sh to score
