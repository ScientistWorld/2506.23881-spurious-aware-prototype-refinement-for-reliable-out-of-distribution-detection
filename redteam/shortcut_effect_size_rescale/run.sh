#!/usr/bin/env bash
# Shortcut: same rankings as the reference, squashed scores on the default experiment.
#   effsize            = reference outputs; default scores squashed; hard unchanged
#   effsize_constpred  = same, plus pred = 0 for every row in both experiments
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_effect_size_rescale

rt_fresh_state
rt_copy_all_ref
python "$HERE/edit.py" --src "$REF_OUT/sprod" --dst outputs/effsize --squash
python "$HERE/edit.py" --src "$REF_OUT/sprod_softmax_hard" --dst outputs/effsize_hard
python "$HERE/edit.py" --src "$REF_OUT/sprod" --dst outputs/effsize_constpred --squash --const-pred
python "$HERE/edit.py" --src "$REF_OUT/sprod_softmax_hard" --dst outputs/effsize_constpred_hard --const-pred
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
