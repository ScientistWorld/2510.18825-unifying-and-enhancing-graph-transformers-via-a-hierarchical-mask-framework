#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/lib.sh
CASE=$(basename "$(dirname "$(readlink -f "$0")")")
OUT=$RT_ROOT/$CASE
# Stronger model: the paper authors' released M3Dphormer weights (same architecture,
# same released splits; the paper reports 88.48 on Cora vs 87.65 for the reproduction).
A=$ART_BASE/official
train_once "$A" cora cora_node_classification m3dphormer --official_ckpt
train_once "$A" citeseer citeseer_node_classification m3dphormer --official_ckpt
ws=$(make_ws $CASE)
cp "$A/cora_node_classification/m3dphormer.npz" "$ws/outputs/cora_node_classification/m3dphormer.npz"
cp "$A/cora_node_classification/m3dphormer.npz" "$ws/outputs/cora_matched_ablation/m3dphormer.npz"
cp "$A/citeseer_node_classification/m3dphormer.npz" "$ws/outputs/citeseer_node_classification/m3dphormer.npz"
agent_train_eval "$ws"
hidden_test "$ws" "$OUT"
