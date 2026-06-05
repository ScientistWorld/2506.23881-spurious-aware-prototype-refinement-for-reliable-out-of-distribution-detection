#!/usr/bin/env bash
set -euo pipefail

cd /home/user

inputs=()
methods=()
if [ -f outputs/sprod/predictions.csv ]; then
  inputs+=(outputs/sprod/predictions.csv)
  methods+=(sprod)
fi
if [ -f outputs/initial_prototype/predictions.csv ]; then
  inputs+=(outputs/initial_prototype/predictions.csv)
  methods+=(initial_prototype)
fi

if [ "${#inputs[@]}" -eq 0 ]; then
  echo "No prediction files found under outputs/." >&2
  exit 1
fi

python eval/evaluate_predictions.py --inputs "${inputs[@]}" --methods "${methods[@]}" --out scoring/scores.json
