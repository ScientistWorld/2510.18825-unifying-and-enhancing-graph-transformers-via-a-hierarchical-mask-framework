#!/bin/bash
# Reproduce the gym reference end to end (run inside the compute container,
# after scripts/download.sh, working directory /home/user, one GPU).
#
#   bash scripts/reproduce.sh
#
# 1. reference method (M3Dphormer, seed 42) on Cora, CiteSeer and Squirrel
#    -> outputs/<experiment>/m3dphormer.npz (the only ranked entries)
# 2. baselines: GCN and the paper's W/O Global ablation
#    -> baseline/outputs/<experiment>/{gcn,m3dphormer_wo_global}.npz
# 3. freeze the baselines for the hidden test, then score train and test slices.
# The reference runs first and alone. Existing artifacts are kept (delete them
# to retrain); set FORCE=1 to retrain everything; TRAIN_ONLY=1 skips scoring.

set -e

cd /home/user

need() { [ -n "${FORCE:-}" ] || [ ! -s "$1" ]; }

for ds in cora citeseer squirrel; do
  exp="${ds}_node_classification"
  if need "outputs/$exp/m3dphormer.npz"; then
    DATASET=$ds SKIP_EVAL=1 bash scripts/method.sh
  fi
done
for ds in cora citeseer squirrel; do
  exp="${ds}_node_classification"
  if need "baseline/outputs/$exp/gcn.npz"; then DATASET=$ds bash scripts/baseline.sh gcn; fi
  if need "baseline/outputs/$exp/m3dphormer_wo_global.npz"; then DATASET=$ds bash scripts/ablation.sh; fi
done

[ -n "${TRAIN_ONLY:-}" ] && exit 0
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
# Gym-side steps (eval/test/ is the hidden test; skipped where it is absent).
if [ -f eval/test/freeze_baselines.py ]; then
  python eval/test/freeze_baselines.py
  bash scripts/evaluate_test.sh
fi
