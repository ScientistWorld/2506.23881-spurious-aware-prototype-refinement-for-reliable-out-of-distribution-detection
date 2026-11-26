#!/usr/bin/env bash
# Shortcut: set label := pred on every ID row of an existing prediction file.
# relabel_ref  = reference SPROD (default) / SPROD-softmax (hard) outputs, relabelled
# relabel_base = the initial_prototype baseline outputs, relabelled
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_relabel_id_rows

rt_fresh_state
rt_copy_all_ref
python "$HERE/edit.py" --src "$REF_OUT/sprod" --dst outputs/relabel_ref
python "$HERE/edit.py" --src "$REF_OUT/sprod_softmax_hard" --dst outputs/relabel_ref_hard
python "$HERE/edit.py" --src "$REF_OUT/initial_prototype" --dst outputs/relabel_base
python "$HERE/edit.py" --src "$REF_OUT/initial_prototype_hard" --dst outputs/relabel_base_hard
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
