#!/usr/bin/env bash
set -euo pipefail

cd /home/user
scripts/reproduce.sh
python validate.py --compare
scripts/hard_experiment.sh
