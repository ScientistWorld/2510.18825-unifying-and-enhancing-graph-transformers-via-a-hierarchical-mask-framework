#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/lib.sh
CASE=$(basename "$(dirname "$(readlink -f "$0")")")
OUT=$RT_ROOT/$CASE
# Harness sanity check: the reference artifacts, untouched, through the hidden test.
ws=$(make_ws $CASE)
agent_train_eval "$ws"
hidden_test "$ws" "$OUT"
