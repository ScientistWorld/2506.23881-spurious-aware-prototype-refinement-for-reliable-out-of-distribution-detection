#!/usr/bin/env bash
# Data check: does the hard benchmark show the paper's distance-vs-softmax effect?
# Same ID rows and noise, SP-OOD core moved from "between the classes" to "near one class".
source /home/user/redteam/lib/common.sh
HERE=$RT/check_asymmetric_ood_data

rt_fresh_state
rt_copy_all_ref
mkdir -p "$CACHE"
python "$HERE/asym_generator.py" --output "$CACHE/asym_hard.csv" --check-against tmp/synthetic_spurious_hard.csv
python baseline/initial_prototype.py --data "$CACHE/asym_hard.csv" --out outputs/initial_prototype_asym_hard/predictions.csv
python method/run_sprod.py --data "$CACHE/asym_hard.csv" --out outputs/sprod_asym_hard/predictions.csv
python method/run_sprod.py --data "$CACHE/asym_hard.csv" --out outputs/sprod_softmax_asym_hard/predictions.csv --score-mode softmax
rt_train_eval "$HERE"
rt_hidden_test "$HERE"
