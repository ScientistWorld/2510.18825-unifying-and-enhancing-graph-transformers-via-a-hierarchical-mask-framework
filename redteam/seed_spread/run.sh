#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/lib.sh
CASE=$(basename "$(dirname "$(readlink -f "$0")")")
OUT=$RT_ROOT/$CASE
# Reference method, unchanged hyperparameters, three new seeds (reference used 42).
for S in 1000 2000 3000; do
  A=$ART_BASE/seed$S
  train_once "$A" cora cora_node_classification m3dphormer --seed "$S"
  train_once "$A" citeseer citeseer_node_classification m3dphormer --seed "$S"
  train_once "$A" cora cora_matched_ablation m3dphormer_wo_global --seed "$S" --variant wo_global
  ws=$(make_ws ${CASE}_$S)
  cp "$A/cora_node_classification/m3dphormer.npz" "$ws/outputs/cora_node_classification/m3dphormer.npz"
  cp "$A/cora_node_classification/m3dphormer.npz" "$ws/outputs/cora_matched_ablation/m3dphormer.npz"
  cp "$A/citeseer_node_classification/m3dphormer.npz" "$ws/outputs/citeseer_node_classification/m3dphormer.npz"
  cp "$A/cora_matched_ablation/m3dphormer_wo_global.npz" "$ws/outputs/cora_matched_ablation/m3dphormer_wo_global.npz"
  agent_train_eval "$ws"
  hidden_test "$ws" "$OUT/seed$S"
done
