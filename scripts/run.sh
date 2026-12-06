#!/bin/bash
# Reproduce the gym reference end to end (compute container, workspace at
# /home/user, one GPU, data fetched beforehand by scripts/download.sh).
# Trains the reference first and alone, then the baselines, then scores the
# visible slice and the hidden test (see scripts/reproduce.sh). Existing
# artifacts are kept; set FORCE=1 to retrain.
# The hardening checks (variants and shortcut cases) are run separately with
#   bash redteam/hardening/run_all.sh

cd /home/user

bash scripts/reproduce.sh
