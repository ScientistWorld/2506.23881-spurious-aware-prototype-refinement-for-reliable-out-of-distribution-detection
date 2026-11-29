#!/usr/bin/env bash
# Reproduce the reference end to end: score every registered predictor
# (SPROD + baselines, predictors/*.sh) on the development data and on the
# hidden test (scoring/scores_{train,test}.json, scoring/scores.json), then
# validate. The hardening checks are in redteam/hardening/run_checks.sh.
set -euo pipefail
cd /home/user
python -c "import numpy, sklearn; print('numpy', numpy.__version__, 'sklearn', sklearn.__version__)"
bash scripts/reproduce.sh
python validate.py --post-design
