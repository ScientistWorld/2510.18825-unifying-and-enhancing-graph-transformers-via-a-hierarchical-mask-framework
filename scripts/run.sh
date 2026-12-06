#!/bin/bash
# Hardening job (final iteration). The reference and baseline artifacts from the
# previous job are reused: no code they run on changed (only eval/ did), so the
# reference is rescored, not retrained (delete outputs/ and baseline/outputs/ to
# retrain from scratch; scripts/reproduce.sh then trains the reference first and alone).
#   1. score the reference with the fixed evaluators (train + hidden test)
#   2. train the extra variants (EMA, lower learning rate) into tmp/hardening/art/
#   3. replay every honest / shortcut case through the hidden test and rank it
# Each stage reports failure without blocking the next one.

cd /home/user

bash scripts/reproduce.sh || echo "STAGE FAILED: reference scoring"
TRAIN_ONLY=1 bash redteam/hardening/run_all.sh || echo "STAGE FAILED: hardening training"
bash redteam/hardening/run_all.sh || echo "STAGE FAILED: hardening cases"
