#!/usr/bin/env bash
set -euo pipefail

cd /home/user
python data/synthetic_spurious.py --output data/synthetic_spurious_embeddings.csv
scripts/baseline.sh
scripts/method.sh
scripts/evaluate.sh
