#!/usr/bin/env bash
set -euo pipefail

cd /home/user
scripts/reproduce.sh
scripts/evaluate_train.sh
scripts/evaluate_test.sh
python validate.py --compare
python validate.py --post-design
