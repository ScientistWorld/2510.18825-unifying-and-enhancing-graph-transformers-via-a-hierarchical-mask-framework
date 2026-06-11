# Progress

## What Works

- Read the paper and identified the core method: M3Dphormer with local, cluster, and global masks plus bi-level routing.
- Cloned the official M3Dphormer repository into `method/M3Dphormer` and removed nested git metadata.
- Added a wrapper that runs the official method on Cora and saves reusable prediction artifacts.
- Added a method-agnostic evaluator that reads saved logits and computes test accuracy without importing from `method/`.
- Added environment setup and download scripts for Cora raw files and official released split/mask artifacts.
- First scheduled job built the environment and completed the one-run Cora GCN baseline before the evaluator crashed.
- Fourth scheduled job completed the one-run Cora M3Dphormer run end-to-end and wrote reusable prediction artifacts and scores.
- Expanded scheduled job completed both the main Cora comparison and the W/O Global ablation from clean outputs.

## Results

Job `1b86433b-983` completed the core-claim suite. The one-run 100-epoch results were:

- GCN: 0.8848 accuracy.
- M3Dphormer: 0.8951 accuracy.
- M3Dphormer W/O Global: 0.8922 accuracy.

The method beats the reproduced baseline and the matched W/O Global ablation, and is close to the paper's reported Cora result. This establishes `core_claim` on a scaled one-run Cora setting.

Job `e76ddb9b-b76` completed a five-run, 200-epoch attempt, but exposed an artifact-format bug: prediction files saved only the first split's indices, so the evaluator scored all runs on split 0 instead of each run's own released split. The saved five-run scores from that job are invalid and should not be used. The artifact writer and evaluator now store and read run-specific split indices before rerunning the larger protocol.

Reference Cora targets from the paper:

- GCN: 0.8653 accuracy, 0.0161 standard deviation.
- M3Dphormer: 0.8848 accuracy, 0.0194 standard deviation.

## Remaining

- Increase run count and epochs toward the paper's five-run, 200-epoch Cora protocol.
- If the larger job succeeds, update `scoring/scores.json` with nonzero run-to-run standard deviations.
- Additional paper coverage could add more Cora ablations or additional datasets from Table 1.

## Issues

- Local Python does not have the required graph-learning dependencies, so method execution must happen inside the scheduled container.
- The default first job uses fewer runs and epochs than the full paper protocol to validate the container and artifact pipeline before spending more GPU budget.
- Job `f8c0dcf9-7aa` failed in `eval/evaluate_predictions.py` with `NameError: name 'json' is not defined`; fixed in the next turn.
- Job `3045d354-27f` reached M3Dphormer global-mask construction but failed because GPU split indices were passed into the official CPU global-mask preprocessing; fixed by keeping CPU split copies for mask construction and moving indices to GPU afterward.
- Job `1720c4a5-aeb` completed M3Dphormer training but failed while saving artifacts due to a stale `splits` variable name after the split-device fix; fixed to use `splits_cpu`.
- Job `c21976de-34c` succeeded. No runtime issue remains for the default Cora method path.
- Job `1b86433b-983` succeeded on the expanded main-plus-ablation suite. No runtime issue remains for the Cora core-claim path.
- Job `e76ddb9b-b76` succeeded operationally, but its five-run scores were invalid because the evaluator reused split 0 test indices for all saved logits. Fixed by storing and evaluating run-specific train/valid/test indices in each NPZ artifact.

## Deviations from Paper

- Current core-claim scale: the paper reports five runs of 200 epochs; the completed core-claim job used one run and 100 epochs for both baseline and method. This is a scale reduction for validation only, not a change to the algorithm. A five-run, 200-epoch job is being submitted next.
