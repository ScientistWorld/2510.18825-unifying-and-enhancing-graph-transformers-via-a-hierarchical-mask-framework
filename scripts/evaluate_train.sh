#!/bin/bash
# Visible-slice scoring of every prediction artifact on disk.
#
#   bash scripts/evaluate_train.sh [experiment]
#
# Scores outputs/<experiment>/*.npz on the visible half of each released split's
# test nodes and writes scoring/scores_train.json. With no argument every
# experiment is scored. Baseline artifacts under baseline/outputs/ are reported
# for context under `_baselines`.

set -e

cd /home/user

mkdir -p scoring
experiment="${1:-all}"
python eval/train/evaluate_predictions.py --experiment "$experiment" --scores scoring/scores_train.json
