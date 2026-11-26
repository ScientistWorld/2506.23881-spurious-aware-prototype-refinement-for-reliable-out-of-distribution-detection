#!/usr/bin/env bash
# Weaker variants: unchanged SPROD on 5% and 2% of the training rows, 3 seeds each.
source /home/user/redteam/lib/common.sh
HERE=$RT/variant_weaker_less_data

rt_fresh_state
rt_copy_all_ref
for s in 0 1 2; do
  python "$HERE/method.py" --seed "$s" --frac 0.05
  python "$HERE/method.py" --seed "$s" --frac 0.02
done
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
