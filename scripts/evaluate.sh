#!/usr/bin/env bash
set -euo pipefail

cd /home/user

inputs=()
methods=()
experiments=()
if [ -f outputs/sprod/predictions.csv ]; then
  inputs+=(outputs/sprod/predictions.csv)
  methods+=(sprod)
  experiments+=(synthetic_spurious_ood)
fi
if [ -f outputs/sprod_softmax/predictions.csv ]; then
  inputs+=(outputs/sprod_softmax/predictions.csv)
  methods+=(sprod_softmax)
  experiments+=(synthetic_spurious_ood)
fi
if [ -f outputs/initial_prototype/predictions.csv ]; then
  inputs+=(outputs/initial_prototype/predictions.csv)
  methods+=(initial_prototype)
  experiments+=(synthetic_spurious_ood)
fi
if [ -f outputs/sprod_hard/predictions.csv ]; then
  inputs+=(outputs/sprod_hard/predictions.csv)
  methods+=(sprod)
  experiments+=(synthetic_spurious_ood_hard)
fi
if [ -f outputs/sprod_softmax_hard/predictions.csv ]; then
  inputs+=(outputs/sprod_softmax_hard/predictions.csv)
  methods+=(sprod_softmax)
  experiments+=(synthetic_spurious_ood_hard)
fi
if [ -f outputs/initial_prototype_hard/predictions.csv ]; then
  inputs+=(outputs/initial_prototype_hard/predictions.csv)
  methods+=(initial_prototype)
  experiments+=(synthetic_spurious_ood_hard)
fi
if [ -f outputs/sprod_score_ablation/predictions.csv ]; then
  inputs+=(outputs/sprod_score_ablation/predictions.csv)
  methods+=(sprod)
  experiments+=(synthetic_scoring_ablation)
fi
if [ -f outputs/sprod_softmax_score_ablation/predictions.csv ]; then
  inputs+=(outputs/sprod_softmax_score_ablation/predictions.csv)
  methods+=(sprod_softmax)
  experiments+=(synthetic_scoring_ablation)
fi
if [ -f outputs/initial_prototype_score_ablation/predictions.csv ]; then
  inputs+=(outputs/initial_prototype_score_ablation/predictions.csv)
  methods+=(initial_prototype)
  experiments+=(synthetic_scoring_ablation)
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
