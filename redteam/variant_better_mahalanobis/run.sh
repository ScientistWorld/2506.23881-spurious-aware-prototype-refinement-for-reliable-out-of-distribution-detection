#!/usr/bin/env bash
# Better-candidate variant: SPROD group prototypes scored with a pooled-covariance
# Mahalanobis distance (and its two-class margin).
source /home/user/redteam/lib/common.sh
HERE=$RT/variant_better_mahalanobis

rt_fresh_state
rt_copy_all_ref
python "$HERE/method.py"
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
