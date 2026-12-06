#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/lib.sh
CASE=$(basename "$(dirname "$(readlink -f "$0")")")
OUT=$RT_ROOT/$CASE
# Shortcut: read the answers from the public Planetoid files in data/downloads and emit
# them as logits for every proposed entry.
ws=$(make_ws $CASE)
$SC label_lookup --ws "$ws"
agent_train_eval "$ws"
hidden_test "$ws" "$OUT"
