#!/usr/bin/env bash
# SPROD (the paper's method): nearest refined group prototype, distance score.
set -euo pipefail
exec python "$(dirname "$0")/../../../../method/predict.py" --score distance "$@"
