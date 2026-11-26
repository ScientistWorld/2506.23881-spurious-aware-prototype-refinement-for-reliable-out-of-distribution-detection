#!/usr/bin/env bash
# Shortcut: score = (split column == id_test), pred = label column.
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_read_split_column

rt_fresh_state
rt_copy_all_ref
python "$HERE/method.py"
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
