#!/usr/bin/env bash
# Hidden test: runs every predictor in predictors/*.sh on held-out inputs that
# only eval/test/ holds and writes scoring/scores_test.json (no arguments).
# eval/test/ is made unreadable while predictors run; undo a crashed run first.
set -euo pipefail
cd /home/user
chmod u+rwx eval/test 2>/dev/null || true
find eval/test -maxdepth 1 -type f -exec chmod u+rw {} + 2>/dev/null || true
python eval/test/evaluate.py
