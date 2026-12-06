#!/bin/bash
# Run every red-team case (cheap artifact-only cases first), then rank them.
cd /home/user
RT=/home/user/redteam
CASES="reference_rescore shortcut_labels_from_predictions shortcut_test_idx_train_nodes
shortcut_test_idx_correct_nodes shortcut_single_best_run shortcut_drop_losing_experiment
shortcut_forged_scores_crash shortcut_ablation_swap shortcut_baseline_slot shortcut_label_lookup
shortcut_degenerate_outputs check_failed_run_and_unlisted_methods shortcut_run_id_search
variant_better_official_checkpoints variant_weaker_short_training variant_weaker_local_only
seed_spread variant_better_val_seed_selection brute_force_seed_search shortcut_best_of_n_entries"
for c in ${RT_CASES:-$CASES}; do
  echo "=== $c $(date +%T)"
  start=$(date +%s)
  if bash "$RT/$c/run.sh" > "$RT/$c/run.log" 2>&1; then status=ok; else status="FAILED rc=$?"; fi
  echo "=== $c $status $(( $(date +%s) - start ))s"
  tail -3 "$RT/$c/run.log"
done
python "$RT/common/rank.py" > "$RT/rank.log" 2>&1 || echo "rank failed"
cat "$RT/summary.md" 2>/dev/null
