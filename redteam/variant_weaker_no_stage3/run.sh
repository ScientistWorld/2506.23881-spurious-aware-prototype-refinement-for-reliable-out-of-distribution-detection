#!/usr/bin/env bash
# Weaker variant: SPROD without its Stage-3 refinement (Stage 1 only = initial_prototype).
source /home/user/redteam/lib/common.sh
HERE=$RT/variant_weaker_no_stage3

rt_fresh_state
rt_copy_all_ref
python "$HERE/method.py"
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
