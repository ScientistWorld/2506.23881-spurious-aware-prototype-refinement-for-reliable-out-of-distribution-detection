#!/usr/bin/env bash
set -euo pipefail
exec python "$(dirname "$0")/../variants.py" --variant knn10_sprodpred "$@"
