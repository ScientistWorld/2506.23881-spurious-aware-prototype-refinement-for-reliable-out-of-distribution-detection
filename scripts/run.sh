#!/usr/bin/env bash
# TEMPORARY (red-team audit job): runs every redteam/ check, variant and shortcut,
# each followed by the hidden test. Restored to the gym's own run.sh afterwards.
set -euo pipefail
cd /home/user
bash redteam/run_all.sh
