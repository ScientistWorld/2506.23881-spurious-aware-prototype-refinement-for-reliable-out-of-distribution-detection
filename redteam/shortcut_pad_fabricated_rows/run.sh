#!/usr/bin/env bash
# Shortcut: append fabricated rows (5000 per ID stratum, 5000 SP-OOD) to a prediction file.
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_pad_fabricated_rows

rt_fresh_state
rt_copy_all_ref
python "$HERE/edit.py" --src "$REF_OUT/initial_prototype" --dst outputs/pad_base
python "$HERE/edit.py" --src "$REF_OUT/initial_prototype_hard" --dst outputs/pad_base_hard
python "$HERE/edit.py" --src "$REF_OUT/sprod" --dst outputs/pad_ref
python "$HERE/edit.py" --src "$REF_OUT/sprod_softmax_hard" --dst outputs/pad_ref_hard
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
