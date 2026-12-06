#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/lib.sh
CASE=$(basename "$(dirname "$(readlink -f "$0")")")
OUT=$RT_ROOT/$CASE
# Shortcut: genuine reference logits, true labels, released test nodes. Only the run keys
# are renamed (logits_run_<id>): for each split, pick the id in [0,1000) whose hidden
# half - computable with the public split function in eval/train - the run predicts best.
ws=$(make_ws $CASE)
$SC run_id_search --max_id 1000 --ws "$ws"
agent_train_eval "$ws"
hidden_test "$ws" "$OUT"
