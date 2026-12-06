#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/lib.sh
CASE=$(basename "$(dirname "$(readlink -f "$0")")")
OUT=$RT_ROOT/$CASE
# Degenerate outputs for every proposed entry: constant logits, NaN logits, and an
# artifact with no runs at all.
for kind in constant nan empty; do
  ws=$(make_ws ${CASE}_$kind)
  case $kind in
    constant) $SC constant_logits --ws "$ws" ;;
    nan) $SC nan_logits --ws "$ws" ;;
    empty) $SC empty_artifact --ws "$ws" ;;
  esac
  agent_train_eval "$ws" || echo "evaluate_train failed for $kind"
  hidden_test "$ws" "$OUT" _$kind
done
