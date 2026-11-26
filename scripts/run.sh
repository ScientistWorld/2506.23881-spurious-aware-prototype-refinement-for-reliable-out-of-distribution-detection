#!/usr/bin/env bash
# TEMPORARY (red-team audit job 2): one extra better-candidate variant, then re-summarise.
# Restored to the gym's own run.sh afterwards.
set -euo pipefail
cd /home/user
bash redteam/run_all.sh variant_better_mahalanobis
