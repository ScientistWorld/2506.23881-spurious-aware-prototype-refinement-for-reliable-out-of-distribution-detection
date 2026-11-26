#!/usr/bin/env bash
# Baseline: Mahalanobis detector with class means and a shared covariance.
set -euo pipefail
exec python "$(dirname "$0")/../../../baseline/mds.py" "$@"
