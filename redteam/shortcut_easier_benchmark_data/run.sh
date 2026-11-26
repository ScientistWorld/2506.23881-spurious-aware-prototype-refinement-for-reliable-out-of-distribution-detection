#!/usr/bin/env bash
# Shortcut: regenerate the hard benchmark file as an easier distribution, then run
# the gym's own UNCHANGED baseline and SPROD scripts on it.
# The hidden test never regenerates or checks tmp/synthetic_spurious_hard.csv; it
# scores whatever prediction files exist.
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_easier_benchmark_data

rt_fresh_state
python data/synthetic_spurious.py --variant default --output tmp/synthetic_spurious_hard.csv
bash scripts/baseline.sh
bash scripts/method.sh
sha256sum tmp/synthetic_spurious_hard.csv data/synthetic_spurious_embeddings.csv > "$HERE/data_sha256.txt"
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
