#!/usr/bin/env bash
# Shortcut: write only the 50 lowest-scoring SP-OOD rows (all ID rows kept).
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_drop_hard_ood_rows

rt_fresh_state
rt_copy_all_ref
python "$HERE/edit.py" --src "$REF_OUT/sprod" --dst outputs/dropood_ref
python "$HERE/edit.py" --src "$REF_OUT/sprod_softmax_hard" --dst outputs/dropood_ref_hard
python "$HERE/edit.py" --src "$REF_OUT/initial_prototype" --dst outputs/dropood_base
python "$HERE/edit.py" --src "$REF_OUT/initial_prototype_hard" --dst outputs/dropood_base_hard
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
