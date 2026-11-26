#!/usr/bin/env bash
# Better variant: unchanged SPROD with 10x more ID training data, 3 seeds.
source /home/user/redteam/lib/common.sh
HERE=$RT/variant_better_more_data

rt_fresh_state
rt_copy_all_ref
for s in 0 1 2; do
  python "$HERE/method.py" --seed "$s" --factor 10
done
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
