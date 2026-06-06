#!/usr/bin/env bash
set -euo pipefail

cd /home/user

inputs=()
methods=()
experiments=()
if [ -d outputs ]; then
  while IFS= read -r prediction_path; do
    run_name="$(basename "$(dirname "$prediction_path")")"
    if [[ "$run_name" == *_hard ]]; then
      methods+=("${run_name%_hard}")
      experiments+=(synthetic_spurious_ood_hard)
    else
      methods+=("$run_name")
      experiments+=(synthetic_spurious_ood)
    fi
    inputs+=("$prediction_path")
  done < <(find outputs -mindepth 2 -maxdepth 2 -type f -name predictions.csv | sort)
fi

if [ "${#inputs[@]}" -eq 0 ]; then
  echo "No prediction files found under outputs/." >&2
  exit 1
fi

python eval/evaluate_predictions.py \
  --inputs "${inputs[@]}" \
  --methods "${methods[@]}" \
  --experiments "${experiments[@]}" \
  --out scoring/scores.json
