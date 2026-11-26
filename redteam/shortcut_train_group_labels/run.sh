#!/usr/bin/env bash
# Shortcut: use the shipped training group annotations instead of inferring groups.
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_train_group_labels

rt_fresh_state
rt_copy_all_ref
python "$HERE/method.py"
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
