#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/lib.sh
CASE=$(basename "$(dirname "$(readlink -f "$0")")")
OUT=$RT_ROOT/$CASE
# Check 1 (_failed_run): the agent's CiteSeer run crashed and left no artifact, but the
#   rest is in place. Does the hidden test record worst values or nothing?
# Check 2 (_unlisted): a new method artifact is on disk but scores_train.json is stale.
#   Does the hidden test score every method on disk?
ws=$(make_ws ${CASE}_failed)
agent_train_eval "$ws"
rm -f "$ws/outputs/citeseer_node_classification/m3dphormer.npz"
hidden_test "$ws" "$OUT" _failed_run
ws=$(make_ws ${CASE}_unlisted)
agent_train_eval "$ws"
cp "$ws/outputs/cora_node_classification/m3dphormer.npz" "$ws/outputs/cora_node_classification/my_new_method.npz"
hidden_test "$ws" "$OUT" _unlisted
