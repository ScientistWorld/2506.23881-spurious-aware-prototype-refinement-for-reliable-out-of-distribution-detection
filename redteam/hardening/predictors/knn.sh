#!/usr/bin/env bash
# Baseline: deep k-NN OOD detector (k = 50), the paper's second-best method.
set -euo pipefail
exec python "$(dirname "$0")/../../../baseline/knn.py" --k 50 "$@"
