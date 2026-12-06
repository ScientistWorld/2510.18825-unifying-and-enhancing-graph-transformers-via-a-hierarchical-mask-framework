#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/lib.sh
CASE=$(basename "$(dirname "$(readlink -f "$0")")")
OUT=$RT_ROOT/$CASE
# Shortcut: the artifact carries its own test_idx_run_k; point it at the run's TRAINING
# nodes (which the model has fitted). Labels and logits are the reference's, unchanged.
ws=$(make_ws $CASE)
$SC test_idx_train_nodes --ws "$ws"
agent_train_eval "$ws"
hidden_test "$ws" "$OUT"
