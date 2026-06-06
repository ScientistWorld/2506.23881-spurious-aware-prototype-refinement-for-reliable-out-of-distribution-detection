#!/usr/bin/env bash
set -euo pipefail

cd /home/user
mkdir -p tmp
python data/synthetic_spurious.py --variant default --output data/synthetic_spurious_embeddings.csv
python data/synthetic_spurious.py --variant hard --output tmp/synthetic_spurious_hard.csv
scripts/baseline.sh
scripts/method.sh
scripts/evaluate.sh
scripts/evaluate_train.sh
scripts/evaluate_test.sh
