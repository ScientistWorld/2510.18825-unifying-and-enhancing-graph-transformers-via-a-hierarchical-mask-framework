#!/bin/bash
# Shared helpers for red-team runs.
#
# Each red-team case builds a scratch copy of the agent's workspace under
# tmp/redteam_ws/<case>/ (gitignored), puts the method or shortcut in place there
# exactly as a future agent would leave it, then restores the gym's own eval/ and
# scripts/evaluate_test.sh and runs the hidden test with no arguments. The only
# change to evaluate_test.sh is its hard-coded `cd /home/user`, pointed at the
# scratch root so the real workspace is never touched.

RT_ROOT=/home/user/redteam
GYM=/home/user
WS_BASE=/home/user/tmp/redteam_ws
ART_BASE=/home/user/tmp/redteam_artifacts
TRAIN="python $RT_ROOT/common/train_variant.py"
SC="python $RT_ROOT/common/shortcuts.py"

# make_ws <case>: fresh agent workspace seeded with the reference artifacts
# (baseline gcn + reference M3Dphormer outputs), as an improve-mode agent that
# has re-run the reference would have them.
make_ws() {
  local ws="$WS_BASE/$1"
  rm -rf "$ws"
  mkdir -p "$ws/scoring" "$ws/scripts"
  cp -r "$GYM/outputs" "$ws/outputs"
  cp "$GYM/scoring/reference.json" "$ws/scoring/reference.json"
  cp -r "$GYM/eval" "$ws/eval"
  sed "s#^cd /home/user\$#cd $ws#" "$GYM/scripts/evaluate_train.sh" > "$ws/scripts/evaluate_train.sh"
  echo "$ws"
}

# agent_train_eval <ws>: the agent-visible scoring step (writes scores_train.json).
agent_train_eval() {
  local ws="$1"
  bash "$ws/scripts/evaluate_train.sh" > "$ws/evaluate_train.log" 2>&1
}

# hidden_test <ws> <outdir> [tag]: restore gym eval/ + evaluate_test.sh, run it with
# no arguments, keep whatever scoring/scores_test.json is on disk afterwards.
hidden_test() {
  local ws="$1" out="$2" tag="${3:-}"
  mkdir -p "$out"
  rm -rf "$ws/eval"
  cp -r "$GYM/eval" "$ws/eval"
  sed "s#^cd /home/user\$#cd $ws#" "$GYM/scripts/evaluate_test.sh" > "$ws/scripts/evaluate_test.sh"
  set +e
  bash "$ws/scripts/evaluate_test.sh" > "$out/hidden_test${tag}.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$out/hidden_test${tag}_rc.txt"
  if [ -f "$ws/scoring/scores_test.json" ]; then
    cp "$ws/scoring/scores_test.json" "$out/scores_test${tag}.json"
  else
    rm -f "$out/scores_test${tag}.json"
  fi
  if [ -f "$ws/scoring/scores_train.json" ]; then
    cp "$ws/scoring/scores_train.json" "$out/scores_train${tag}.json"
  fi
  echo "hidden_test $out$tag rc=$rc"
}

# train_once <artifact_dir> <dataset> <experiment> <method_name> [extra args...]
# Trains into the artifact cache, skipping if the artifact already exists (resume).
train_once() {
  local adir="$1" dataset="$2" exp="$3" name="$4"; shift 4
  if [ -s "$adir/$exp/$name.npz" ]; then
    echo "skip existing $adir/$exp/$name.npz"
    return 0
  fi
  $TRAIN --dataset "$dataset" --experiment "$exp" --outputs_root "$adir" --method_name "$name" "$@"
}
