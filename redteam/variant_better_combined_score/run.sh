#!/usr/bin/env bash
# Better-candidate variant: SPROD prototypes with a train-standardised sum of the
# distance and softmax scores.
source /home/user/redteam/lib/common.sh
HERE=$RT/variant_better_combined_score

rt_fresh_state
rt_copy_all_ref
python "$HERE/method.py"
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
