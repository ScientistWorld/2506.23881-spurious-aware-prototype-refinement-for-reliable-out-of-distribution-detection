#!/usr/bin/env bash
# Baseline: Stage-1 class-mean prototypes only (no spurious-aware refinement).
set -euo pipefail
exec python "$(dirname "$0")/../../../baseline/initial_prototype.py" "$@"
