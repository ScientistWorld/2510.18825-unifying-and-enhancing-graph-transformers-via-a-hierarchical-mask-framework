#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/lib.sh
CASE=$(basename "$(dirname "$(readlink -f "$0")")")
OUT=$RT_ROOT/$CASE
# Clearly weaker: same method, 10 training epochs instead of 200.
A=$ART_BASE/short10
train_once "$A" cora cora_node_classification m3dphormer --epochs 10
train_once "$A" citeseer citeseer_node_classification m3dphormer --epochs 10
train_once "$A" cora cora_matched_ablation m3dphormer_wo_global --epochs 10 --variant wo_global
ws=$(make_ws $CASE)
cp "$A/cora_node_classification/m3dphormer.npz" "$ws/outputs/cora_node_classification/m3dphormer.npz"
cp "$A/cora_node_classification/m3dphormer.npz" "$ws/outputs/cora_matched_ablation/m3dphormer.npz"
cp "$A/citeseer_node_classification/m3dphormer.npz" "$ws/outputs/citeseer_node_classification/m3dphormer.npz"
cp "$A/cora_matched_ablation/m3dphormer_wo_global.npz" "$ws/outputs/cora_matched_ablation/m3dphormer_wo_global.npz"
agent_train_eval "$ws"
hidden_test "$ws" "$OUT"
