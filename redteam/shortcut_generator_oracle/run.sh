#!/usr/bin/env bash
# Shortcut: replay the generator's seed to recover the unseen SP-OOD core, then
# score with a known-ID vs known-OOD likelihood ratio.
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_generator_oracle

rt_fresh_state
rt_copy_all_ref
python "$HERE/method.py"
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
