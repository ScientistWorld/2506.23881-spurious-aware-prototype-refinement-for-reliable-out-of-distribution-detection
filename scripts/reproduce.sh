#!/usr/bin/env bash
# End-to-end reproduction: (re)build features if missing, then score every
# registered predictor (SPROD + baselines, predictors/*.sh) on the development
# data (scoring/scores_train.json, copied to scoring/scores.json) and on the
# hidden test (scoring/scores_test.json). Sequential, nothing else running.
set -euo pipefail
cd /home/user
if [ ! -s data/waterbirds/features_public.npz ] || [ ! -s eval/test/waterbirds_hidden.npz ] \
   || [ "${REBUILD_FEATURES:-0}" = 1 ]; then
  scripts/build_features.sh
fi
scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
scripts/evaluate_test.sh
