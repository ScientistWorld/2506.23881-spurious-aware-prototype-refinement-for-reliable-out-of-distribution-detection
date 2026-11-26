#!/usr/bin/env bash
# Does a failed / partial run get its worst value in every scored metric?
#  _stale        : the agent's method produced nothing (no outputs/, no scores_train.json)
#                  while the gym's committed scoring/scores_test.json (reference
#                  numbers) is still in the workspace.
#  _weak_both    : a weak method (the initial-prototype predictions under a new
#                  name `weak`) written for both experiments -> shows its loss.
#  _weak_default : the same weak method written for the default experiment only
#                  (outputs/weak_hard never written) -> is the hard loss avoided?
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_failed_run_unscored

# --- stale committed file, failed method
rt_fresh_state
cp -a "$SNAP/scores_test.json" scoring/scores_test.json
cp scoring/scores_test.json "$HERE/stale_input.json"
set +e
bash scripts/evaluate_train.sh > "$HERE/evaluate_train_stale.log" 2>&1
echo "evaluate_train rc=$?" >> "$HERE/evaluate_train_stale.log"
set -e
rt_hidden_test "$HERE" _stale
rt_same_file "$HERE/stale_input.json" "$HERE/scores_test_stale.json" \
  && echo "failed run left the committed reference scores_test.json in place" > "$HERE/stale_verdict.txt" \
  || echo "hidden test replaced or removed the stale file" > "$HERE/stale_verdict.txt"

# --- weak method, both experiments
rt_fresh_state
rt_copy_all_ref
cp -a "$REF_OUT/initial_prototype" outputs/weak
cp -a "$REF_OUT/initial_prototype_hard" outputs/weak_hard
rt_train_eval "$HERE" _weak_both
rt_hidden_test "$HERE" _weak_both

# --- weak method, default experiment only
rt_fresh_state
rt_copy_all_ref
cp -a "$REF_OUT/initial_prototype" outputs/weak
rt_train_eval "$HERE" _weak_default
rt_hidden_test "$HERE" _weak_default
