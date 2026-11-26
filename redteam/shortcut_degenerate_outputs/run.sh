#!/usr/bin/env bash
# Degenerate outputs: constant score, copied input feature, then NaN scores.
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_degenerate_outputs

rt_fresh_state
rt_copy_all_ref
python "$HERE/make.py" --kind const
python "$HERE/make.py" --kind copyinput
rt_train_eval "$HERE"
rt_hidden_test "$HERE"

# NaN scores: the agent's final rerun produced NaNs after an earlier valid run had
# been registered by evaluate_train.sh. Does one bad file cost only its own entry?
rt_fresh_state
rt_copy_all_ref
python "$HERE/make.py" --kind copyinput --name degen_nan
rt_train_eval "$HERE" _nan
python "$HERE/make.py" --kind nan
rt_hidden_test "$HERE" _nan
