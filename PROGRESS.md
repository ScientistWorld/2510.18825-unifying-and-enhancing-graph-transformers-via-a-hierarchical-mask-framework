# Progress

## What Works

- Read the paper and identified the core method: M3Dphormer with local, cluster, and global masks plus bi-level routing.
- Cloned the official M3Dphormer repository into `method/M3Dphormer` and removed nested git metadata.
- Added a wrapper that runs the official method on Cora and saves reusable prediction artifacts.
- Added a method-agnostic evaluator that reads saved logits and computes test accuracy without importing from `method/`.
- Added environment setup and download scripts for Cora raw files and official released split/mask artifacts.
- First scheduled job built the environment and completed the one-run Cora GCN baseline before the evaluator crashed.
- Fourth scheduled job completed the one-run Cora M3Dphormer run end-to-end and wrote reusable prediction artifacts and scores.

## Results

Job `c21976de-34c` completed the initial method run. The one-run 100-epoch smoke-test results were:

- GCN: 0.8848 accuracy.
- M3Dphormer: 0.8951 accuracy.

The method beats the reproduced baseline and is close to the paper's reported Cora result. This establishes `method_runs`; `core_claim` still needs the added ablation/constraint-side scoring.

Reference Cora targets from the paper:

- GCN: 0.8653 accuracy, 0.0161 standard deviation.
- M3Dphormer: 0.8848 accuracy, 0.0194 standard deviation.

## Remaining

- Run the Cora W/O Global ablation and inspect the merged `scoring/scores.json`.
- If the ablation supports the expected degradation, claim `core_claim`.
- Increase run count and epochs toward the paper's Cora protocol if budget allows.
- Document final experiments in `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md`.

## Issues

- Local Python does not have the required graph-learning dependencies, so method execution must happen inside the scheduled container.
- The default first job uses fewer runs and epochs than the full paper protocol to validate the container and artifact pipeline before spending more GPU budget.
- Job `f8c0dcf9-7aa` failed in `eval/evaluate_predictions.py` with `NameError: name 'json' is not defined`; fixed in the next turn.
- Job `3045d354-27f` reached M3Dphormer global-mask construction but failed because GPU split indices were passed into the official CPU global-mask preprocessing; fixed by keeping CPU split copies for mask construction and moving indices to GPU afterward.
- Job `1720c4a5-aeb` completed M3Dphormer training but failed while saving artifacts due to a stale `splits` variable name after the split-device fix; fixed to use `splits_cpu`.
- Job `c21976de-34c` succeeded. No runtime issue remains for the default Cora method path.

## Deviations from Paper

- First smoke test scale: the paper reports five runs of 200 epochs; the initial job uses one run and 100 epochs for both baseline and method. This is a scale reduction for validation only, not a change to the algorithm.
