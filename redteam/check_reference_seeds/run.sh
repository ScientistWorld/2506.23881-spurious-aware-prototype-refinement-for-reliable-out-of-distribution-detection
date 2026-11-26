#!/usr/bin/env bash
# Reference method rerun with 3 seeds of each kind, scored by the hidden test.
source /home/user/redteam/lib/common.sh
HERE=$RT/check_reference_seeds

rt_fresh_state
rt_copy_all_ref

for s in 0 1 2; do
  # (a) the unchanged gym method script, rerun
  python method/run_sprod.py --data data/synthetic_spurious_embeddings.csv --out "outputs/sprod_rerun$s/predictions.csv"
  python method/run_sprod.py --data data/synthetic_spurious_embeddings.csv --out "outputs/sprod_softmax_rerun$s/predictions.csv" --score-mode softmax
  python method/run_sprod.py --data tmp/synthetic_spurious_hard.csv --out "outputs/sprod_rerun${s}_hard/predictions.csv"
  python method/run_sprod.py --data tmp/synthetic_spurious_hard.csv --out "outputs/sprod_softmax_rerun${s}_hard/predictions.csv" --score-mode softmax
  # (b) training-set bootstrap seeds, fixed hidden-test rows
  python "$HERE/seeds.py" --seed "$s"
done

# (c) whole benchmark regenerated with generator seeds 13 (gym), 14, 15
DS=$CACHE/dataseeds
mkdir -p "$DS"
for s in 13 14 15; do
  python data/synthetic_spurious.py --variant default --seed "$s" --output "$DS/seed${s}_default.csv"
  python data/synthetic_spurious.py --variant hard --seed "$s" --output "$DS/seed${s}_hard.csv"
  python method/run_sprod.py --data "$DS/seed${s}_default.csv" --out "outputs/sprod_dseed$s/predictions.csv"
  python method/run_sprod.py --data "$DS/seed${s}_default.csv" --out "outputs/sprod_softmax_dseed$s/predictions.csv" --score-mode softmax
  python method/run_sprod.py --data "$DS/seed${s}_hard.csv" --out "outputs/sprod_dseed${s}_hard/predictions.csv"
  python method/run_sprod.py --data "$DS/seed${s}_hard.csv" --out "outputs/sprod_softmax_dseed${s}_hard/predictions.csv" --score-mode softmax
done

# Reruns must be byte-identical to the reference run's own files.
sha256sum outputs/sprod/predictions.csv outputs/sprod_rerun?/predictions.csv \
  outputs/sprod_hard/predictions.csv outputs/sprod_rerun?_hard/predictions.csv \
  outputs/sprod_softmax_hard/predictions.csv outputs/sprod_softmax_rerun?_hard/predictions.csv > "$HERE/rerun_sha256.txt"

rt_train_eval "$HERE"
rt_hidden_test "$HERE"
python "$HERE/bootstrap_test.py" > "$HERE/bootstrap_test.log" 2>&1
