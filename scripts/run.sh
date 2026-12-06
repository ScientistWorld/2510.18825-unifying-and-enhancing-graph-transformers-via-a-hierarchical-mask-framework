#!/bin/bash
# Hardening job. Trains everything first (reference first and alone), then
# scores; each stage reports failure without blocking the next one, so a
# scoring bug can be fixed and rescored without retraining.

cd /home/user

python eval/test/build_answers.py || echo "STAGE FAILED: build_answers"
TRAIN_ONLY=1 bash scripts/reproduce.sh || echo "STAGE FAILED: reference + baseline training"
TRAIN_ONLY=1 bash redteam/hardening/run_all.sh || echo "STAGE FAILED: hardening training"
bash scripts/reproduce.sh || echo "STAGE FAILED: reference scoring"
bash redteam/hardening/run_all.sh || echo "STAGE FAILED: hardening cases"
