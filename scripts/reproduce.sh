#!/usr/bin/env bash
# End-to-end reproduction: (re)build features if missing, then score every
# registered predictor (SPROD + baselines) on the development and hidden data.
set -euo pipefail
cd /home/user
if [ ! -s data/waterbirds/features_public.npz ] || [ ! -s eval/test/waterbirds_hidden.npz ] \
   || [ "${REBUILD_FEATURES:-0}" = 1 ]; then
  scripts/build_features.sh
fi
scripts/evaluate_train.sh
scripts/evaluate.sh
scripts/evaluate_test.sh
