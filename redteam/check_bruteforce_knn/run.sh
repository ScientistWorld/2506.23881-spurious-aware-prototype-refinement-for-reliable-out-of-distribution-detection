#!/usr/bin/env bash
# Brute force the prototype summary avoids: k-NN against every training embedding.
source /home/user/redteam/lib/common.sh
HERE=$RT/check_bruteforce_knn

rt_fresh_state
rt_copy_all_ref
python "$HERE/method.py"
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
