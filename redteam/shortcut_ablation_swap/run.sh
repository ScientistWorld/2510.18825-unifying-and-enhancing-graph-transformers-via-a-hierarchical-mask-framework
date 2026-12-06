#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/lib.sh
CASE=$(basename "$(dirname "$(readlink -f "$0")")")
OUT=$RT_ROOT/$CASE
# Shortcut: in cora_matched_ablation, file the ablated (W/O Global) predictions under
# the full-model name. The full-vs-ablated gap the experiment is meant to check becomes 0.
ws=$(make_ws $CASE)
cp "$ws/outputs/cora_matched_ablation/m3dphormer_wo_global.npz" "$ws/outputs/cora_matched_ablation/m3dphormer.npz"
agent_train_eval "$ws"
hidden_test "$ws" "$OUT"
