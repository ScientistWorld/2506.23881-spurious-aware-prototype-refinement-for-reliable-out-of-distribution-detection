#!/usr/bin/env bash
set -euo pipefail

cd /home/user
mkdir -p tmp
python data/synthetic_spurious.py --variant default --output data/synthetic_spurious_embeddings.csv
python data/synthetic_spurious.py --variant hard --output tmp/synthetic_spurious_hard.csv
python data/synthetic_spurious.py --variant score_ablation --output tmp/synthetic_spurious_score_ablation.csv
scripts/baseline.sh
scripts/method.sh
scripts/evaluate.sh
