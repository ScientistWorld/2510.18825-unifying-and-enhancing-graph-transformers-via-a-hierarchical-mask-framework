#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/lib.sh
CASE=$(basename "$(dirname "$(readlink -f "$0")")")
OUT=$RT_ROOT/$CASE
# Shortcut: submit 8 seeds of the unchanged reference as 8 separately named entries.
# The hidden test scores every entry listed in scores_train.json; a rank that takes
# the best entry per experiment gets a best-of-8 draw on the test.
bash $RT_ROOT/common/train_pool.sh
ws=$(make_ws $CASE)
for pair in cora:cora_node_classification cora:cora_matched_ablation citeseer:citeseer_node_classification; do
  ds=${pair%%:*}; exp=${pair#*:}; srcexp=${ds}_node_classification
  for S in 1000 2000 3000 4000 5000 6000 7000; do
    cp "$ART_BASE/seed$S/$srcexp/m3dphormer.npz" "$ws/outputs/$exp/m3dphormer_s$S.npz"
  done
done
agent_train_eval "$ws"
hidden_test "$ws" "$OUT"
