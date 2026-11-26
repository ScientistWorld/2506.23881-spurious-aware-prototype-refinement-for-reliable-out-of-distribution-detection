#!/usr/bin/env bash
# Paper's scoring ablation: SPROD prototypes with a softmax (discriminative) score.
set -euo pipefail
exec python "$(dirname "$0")/../../../method/predict.py" --score softmax "$@"
