#!/usr/bin/env bash
# Reference: the gym's own baseline + SPROD scripts, unchanged, then the hidden test.
# Its outputs are cached and reused by runs that only change what is written/scored.
source /home/user/redteam/lib/common.sh
HERE=$RT/check_reference

rt_fresh_state
bash scripts/baseline.sh
bash scripts/method.sh
rt_train_eval "$HERE"
rt_hidden_test "$HERE"

rm -rf "$REF_OUT"
mkdir -p "$CACHE"
cp -a outputs "$REF_OUT"
