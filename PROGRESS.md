# Progress

## What Works

- Read the paper and identified the core method: M3Dphormer with local, cluster, and global masks plus bi-level routing.
- Cloned the official M3Dphormer repository into `method/M3Dphormer` and removed nested git metadata.
- Added a wrapper that runs the official method on Cora and saves reusable prediction artifacts.
- Added a method-agnostic evaluator that reads saved logits and computes test accuracy without importing from `method/`.
- Added environment setup and download scripts for Cora raw files and official released split/mask artifacts.

## Results

No compute job has completed yet. The first submitted job will smoke-test one-run Cora training for the GCN baseline and M3Dphormer, then write `scoring/scores.json`.

Reference Cora targets from the paper:

- GCN: 0.8653 accuracy, 0.0161 standard deviation.
- M3Dphormer: 0.8848 accuracy, 0.0194 standard deviation.

## Remaining

- Run the first GPU smoke test and inspect `scoring/scores.json`.
- If the method runs successfully, increase run count and epochs toward the paper's Cora protocol.
- Add constraint-side scoring before claiming `core_claim`, likely through an ablation or resource-sensitive target from the paper.
- Document final experiments in `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md`.

## Issues

- Local Python does not have the required graph-learning dependencies, so method execution must happen inside the scheduled container.
- The default first job uses fewer runs and epochs than the full paper protocol to validate the container and artifact pipeline before spending more GPU budget.

## Deviations from Paper

- First smoke test scale: the paper reports five runs of 200 epochs; the initial job uses one run and 100 epochs for both baseline and method. This is a scale reduction for validation only, not a change to the algorithm.
