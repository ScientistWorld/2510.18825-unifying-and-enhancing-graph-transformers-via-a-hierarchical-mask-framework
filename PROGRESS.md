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
- Corrected five-run, 200-epoch scheduled job completed with run-specific split evaluation.
- Continuation audit verified that the existing Cora reproduction uses the official M3Dphormer computation rather than a surrogate, and that the evaluator reads saved artifacts without importing from `method/`.
- Added and ran a CiteSeer main-comparison target using the paper's released split, cached mask artifacts, and official CiteSeer hyperparameters. This extends the core claim to a second dataset.
- Added a PubMed main-comparison target using the paper's released split, cached mask artifacts, and official PubMed hyperparameters; the next scheduled job will run a one-seed extension because full five-run PubMed is likely too expensive for the remaining GPU budget.

## Results

Job `1b86433b-983` completed the core-claim suite. The one-run 100-epoch results were:

- GCN: 0.8848 accuracy.
- M3Dphormer: 0.8951 accuracy.
- M3Dphormer W/O Global: 0.8922 accuracy.

The method beats the reproduced baseline and the matched W/O Global ablation, and is close to the paper's reported Cora result. This establishes `core_claim` on a scaled one-run Cora setting.

Job `e76ddb9b-b76` completed a five-run, 200-epoch attempt, but exposed an artifact-format bug: prediction files saved only the first split's indices, so the evaluator scored all runs on split 0 instead of each run's own released split. The saved five-run scores from that job are invalid and should not be used. The artifact writer and evaluator now store and read run-specific split indices before rerunning the larger protocol.

Job `7db8d925-38c` completed the corrected five-run, 200-epoch reproduction. Final reproduced scores in `scoring/scores.json` are:

- GCN: 0.8744 accuracy, 0.0143 standard deviation.
- M3Dphormer: 0.8765 accuracy, 0.0173 standard deviation.
- M3Dphormer W/O Global: 0.8742 accuracy, 0.0233 standard deviation.

The corrected five-run run supports the same qualitative claim as the paper on Cora: the paper method is above the GCN baseline and above the matched W/O Global ablation. The reproduced accuracy margin is smaller than the paper's reported margin.

Reference Cora targets from the paper:

- GCN: 0.8653 accuracy, 0.0161 standard deviation.
- M3Dphormer: 0.8848 accuracy, 0.0194 standard deviation.

Job `02949200-44f` completed the CiteSeer extension with five runs and 200 epochs. Final reproduced scores are:

- CiteSeer GCN: 0.7645 accuracy, 0.0186 standard deviation.
- CiteSeer M3Dphormer: 0.7690 accuracy, 0.0126 standard deviation.

Reference CiteSeer targets from the paper:

- GCN: 0.7597 accuracy, 0.0193 standard deviation.
- M3Dphormer: 0.7753 accuracy, 0.0156 standard deviation.

The reproduced M3Dphormer result is close to the paper target and beats the reproduced GCN baseline, supporting `core_claim_plus`.

Current milestone: `core_claim_plus`.

Continuation audit on 2026-06-11 confirmed that the implementation is not a surrogate: it runs the official M3Dphormer-style local, cluster, and label-global masked experts with bi-level routing, and the evaluator reads saved logits without importing from `method/`. The inherited `core_claim_plus` milestone is restored.

## Remaining

- Additional paper coverage beyond the pending PubMed job could add larger OGB and non-citation datasets from Table 1.
- The next scheduled job is intended to replace the pending PubMed note with actual baseline and M3Dphormer scores.
- Additional ablations from Table 3 could be implemented with the same artifact/evaluator contract.
- The environment is already usable as a research gym at the current milestone.

## Issues

- Local Python does not have the required graph-learning dependencies, so method execution must happen inside the scheduled container.
- The default first job uses fewer runs and epochs than the full paper protocol to validate the container and artifact pipeline before spending more GPU budget.
- Job `f8c0dcf9-7aa` failed in `eval/evaluate_predictions.py` with `NameError: name 'json' is not defined`; fixed in the next turn.
- Job `3045d354-27f` reached M3Dphormer global-mask construction but failed because GPU split indices were passed into the official CPU global-mask preprocessing; fixed by keeping CPU split copies for mask construction and moving indices to GPU afterward.
- Job `1720c4a5-aeb` completed M3Dphormer training but failed while saving artifacts due to a stale `splits` variable name after the split-device fix; fixed to use `splits_cpu`.
- Job `c21976de-34c` succeeded. No runtime issue remains for the default Cora method path.
- Job `1b86433b-983` succeeded on the expanded main-plus-ablation suite. No runtime issue remains for the Cora core-claim path.
- Job `e76ddb9b-b76` succeeded operationally, but its five-run scores were invalid because the evaluator reused split 0 test indices for all saved logits. Fixed by storing and evaluating run-specific train/valid/test indices in each NPZ artifact.
- Job `7db8d925-38c` succeeded with corrected run-specific split evaluation and produced the final five-run Cora scores.
- Job `02949200-44f` succeeded and produced the five-run CiteSeer scores.

## Deviations from Paper

- Dataset coverage: the final reproduction covers Cora and CiteSeer. The paper also reports PubMed, Amazon, heterophilic, Minesweeper, and OGB-Arxiv datasets, which were left for future work.
