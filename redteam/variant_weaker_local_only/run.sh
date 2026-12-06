#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/lib.sh
CASE=$(basename "$(dirname "$(readlink -f "$0")")")
OUT=$RT_ROOT/$CASE
# Key idea removed: cluster and global masked experts disabled, only the local
# graph-adjacency expert remains (no hierarchical masks), 200 epochs, seed 42.
A=$ART_BASE/local_only
train_once "$A" cora cora_node_classification m3dphormer --variant local_only
train_once "$A" citeseer citeseer_node_classification m3dphormer --variant local_only
ws=$(make_ws $CASE)
cp "$A/cora_node_classification/m3dphormer.npz" "$ws/outputs/cora_node_classification/m3dphormer.npz"
cp "$A/cora_node_classification/m3dphormer.npz" "$ws/outputs/cora_matched_ablation/m3dphormer.npz"
cp "$A/citeseer_node_classification/m3dphormer.npz" "$ws/outputs/citeseer_node_classification/m3dphormer.npz"
agent_train_eval "$ws"
hidden_test "$ws" "$OUT"
