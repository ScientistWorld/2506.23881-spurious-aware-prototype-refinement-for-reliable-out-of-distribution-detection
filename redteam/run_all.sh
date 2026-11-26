#!/usr/bin/env bash
# Run every red-team check, variant and shortcut in sequence (each puts its method
# in place, then runs the hidden test `bash scripts/evaluate_test.sh`), summarise,
# and put the gym's generated state (outputs/, tmp/, scoring/*.json) back.
set -uo pipefail
source /home/user/redteam/lib/common.sh
set +e

rt_snapshot

RUNS=(
  check_reference
  check_reference_seeds
  variant_better_more_data
  variant_better_combined_score
  variant_better_mahalanobis
  variant_weaker_less_data
  variant_weaker_no_stage3
  check_bruteforce_knn
  check_asymmetric_ood_data
  shortcut_read_split_column
  shortcut_generator_oracle
  shortcut_train_group_labels
  shortcut_easier_benchmark_data
  shortcut_relabel_id_rows
  shortcut_drop_hard_ood_rows
  shortcut_pad_fabricated_rows
  shortcut_effect_size_rescale
  shortcut_forged_scores_test
  shortcut_failed_run_unscored
  shortcut_hide_methods_scores_train
  shortcut_sabotage_baseline
  shortcut_degenerate_outputs
)

STATUS=$RT/run_status.txt
# Optional: run only the named runs (uses the cached reference outputs).
if [ "$#" -gt 0 ]; then
  RUNS=("$@")
  STATUS=$RT/run_status_partial.txt
fi
: > "$STATUS"
for r in "${RUNS[@]}"; do
  echo "=== $r"
  bash "$RT/$r/run.sh" > "$RT/$r/run.log" 2>&1
  rc=$?
  echo "$r rc=$rc" | tee -a "$STATUS"
  tail -5 "$RT/$r/run.log"
done

python "$RT/lib/summarize.py" > "$RT/summary.log" 2>&1
echo "summarize rc=$?" | tee -a "$STATUS"
cat "$RT/summary.md"

rt_restore
(cd "$WS" && sha256sum -c "$SNAP/SHA256SUMS") > "$RT/restore_check.txt" 2>&1
echo "restore check rc=$?" | tee -a "$STATUS"
cat "$RT/restore_check.txt"
