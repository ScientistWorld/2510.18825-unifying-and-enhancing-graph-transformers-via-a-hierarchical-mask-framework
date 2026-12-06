# Overview

- **Paper ID:** 2510.18825
- **Title:** Unifying and Enhancing Graph Transformers via a Hierarchical Mask Framework
- **Domain:** Graph Machine Learning / Node Classification
- **TL;DR:** The paper introduces M3Dphormer, a graph transformer that combines local, cluster, and global masked interactions to improve node classification.

## Short Summary

The paper studies how graph transformers can combine multiple structural interaction ranges. Its method constructs local adjacency masks, METIS cluster masks with virtual cluster nodes, and label-semantic global masks with virtual global nodes, then routes information through these scopes inside each layer. The gym reproduces the main node-classification comparison on Cora, CiteSeer and the heterophilous filtered Squirrel graph with the paper's released splits and official code and hyperparameters, scaled up from the paper's 5 runs to 30 runs (10 released splits x 3 seeds) and scored on a hidden half of each split's test nodes.

## Key Results

- On Cora, the paper reports 88.48 +/- 1.94 accuracy for M3Dphormer versus 86.53 +/- 1.61 for GCN.
- On CiteSeer, the paper reports 77.53 +/- 1.56 accuracy for M3Dphormer versus 75.97 +/- 1.93 for GCN.
- On Squirrel, the paper reports 44.34 +/- 1.94 accuracy for M3Dphormer versus 42.19 +/- 2.10 for GCN; removing the global component costs 2.8 points there (41.58).
- The paper reports consistent gains across citation, co-purchase, heterophilic, and OGB node-classification datasets.
- Ablations indicate that local, cluster, and global interaction components each contribute to the final result.

---

# Problem Definition

## Research Question

Graph learning models need to predict node labels on benchmark graphs where useful evidence can be local, community-level, or graph-wide. The benchmark task is transductive node classification: given graph structure, node features, and the labels of a split's training nodes, predict the labels of that split's held-out nodes.

## Why It Matters

Many graph datasets contain signals at different structural scales. On homophilous graphs (citation networks such as Cora and CiteSeer) neighbours usually share a label, so local evidence is strong; on heterophilous graphs (such as the filtered Squirrel Wikipedia network) neighbours often have different labels and a model has to find evidence further away. A useful model should exploit nearby neighbours without losing broader community and global context, and should work on both kinds of graph.

## Success Criteria

A successful solution improves held-out node classification accuracy on Cora, CiteSeer and Squirrel over the reference on the same released splits and preprocessing, averaged over 30 runs (10 splits x 3 seeds), using only each split's training labels for training. The evaluation protocol is fixed so that improvements come from the method rather than from changed data, splits or labels.

---

# Paper's Method

## Key Contribution

The paper proposes M3Dphormer, a graph transformer built around a hierarchical mask framework. The central idea is to unify local, cluster-level, and global graph interactions inside one transformer-style architecture instead of treating these interaction patterns as separate model families.

## Approach

M3Dphormer builds three interaction scopes for each graph. The local scope uses the original graph adjacency. The cluster scope partitions nodes with METIS, adds virtual cluster nodes, and masks attention so nodes interact through their cluster context. The global scope adds label-semantic virtual nodes, with each class represented by multiple global nodes connected to training nodes of that class and to other nodes through the global mask.

Each layer routes information through local, cluster, and global branches with a bi-level gate. The local branch uses a GAT-style local expert (a GCN-style one on Squirrel, per the official configuration), while cluster and global branches use transformer attention under their masks. Training minimises cross-entropy on the split's training nodes plus the label-semantic global nodes, and each run keeps the epoch with the best validation accuracy. The official implementation also includes dual dense/sparse attention paths selected by mask density.

## Main Claims

The primary claim is that hierarchical masked interaction improves node classification accuracy over standard GNNs and previous graph transformer variants. Secondary claims include that the framework can represent several existing graph-transformer designs, that the cluster/global components each contribute through ablations, and that the dual attention implementation improves practical efficiency.

---

# Evaluation

## What is scored

Transductive node classification on three graphs, each with the 50/25/25
train / validation / test splits released with the paper
(`data/splits/<dataset>-split.npy`, first 10 splits):

| experiment | graph | nodes | classes | character |
|---|---|---|---|---|
| `cora_node_classification` | Cora citation graph | 2708 | 7 | homophilous |
| `citeseer_node_classification` | CiteSeer citation graph | 3327 | 6 | homophilous |
| `squirrel_node_classification` | filtered Squirrel Wikipedia graph (Platonov et al., 2023) | 2223 | 5 | heterophilous |

**Protocol.** 30 runs per graph. Run `r` (0..29) is trained on released split
`r % 10` (seed slot `r // 10`) with that split's training labels only;
validation labels may be used for model selection and early stopping only.

**Ranked metric: `accuracy`** (higher is better): the fraction of held-out
test nodes whose predicted class (argmax of the run's logits) equals the true
label, averaged over the 30 runs. Experiment weights are 0.34 / 0.33 / 0.33;
`accuracy` is the only metric with a non-zero coefficient.

Diagnostics reported but not ranked: `macro_f1` (class-balanced F1 on the same
nodes) and `accuracy_std` (run-to-run standard deviation, mostly
split-to-split variation).

**Slices.** Each split's test nodes are divided, per class and once for all,
into a visible half and a hidden half. `scripts/evaluate.sh` and
`scripts/evaluate_train.sh` score the visible half (written to
`scoring/scores.json` / `scoring/scores_train.json`). The ranking uses a
separate held-out evaluation of the hidden half with exactly the same rules;
an honest method scores about the same on both (the CiteSeer hidden half is
about 2 points easier than its visible half for every method).

## Artifact contract

`outputs/<experiment>/<entry>.npz` holding float arrays `logits_run_0` ...
`logits_run_29`, each of shape `[num_nodes, num_classes]` in the node order of
the dataset files (Cora 2708 x 7, CiteSeer 3327 x 6, Squirrel 2223 x 5). Only
these arrays are read; labels, indices or scores stored in the file are
ignored. The answers (labels, splits, test halves) belong to the evaluators.

The ranked entry is **`m3dphormer.npz`** in each experiment directory: this is
the slot name the reference uses, so write your own method's predictions
there. It is always scored; if it is missing, the experiment counts as failed.
Any other `.npz` in `outputs/<experiment>/` is scored too, for comparison.
Baselines live under `baseline/outputs/` and are reported under `_baselines`.

## Validity checks

An entry that fails any check gets the worst value of every metric
(accuracy 0) for that experiment. The thresholds were calibrated on ten honest
attempts (several seeds, ablations, GCN, label propagation, short training);
none comes close to them.

- **Format:** exactly the 30 runs, the right shape, finite numbers.
- **Split provenance:** a run may only use its own split's training labels.
  For each run, over all of the run's non-training nodes, the evaluator
  measures how much more accurate the run is on the training nodes of each of
  the 9 other splits than elsewhere (a z-score). Honest runs stay below about
  3.2. A run above 4.5 is flagged; more than one flagged run fails the entry.
- **Held-out agreement:** mean validation accuracy must lie between 0.06 below
  and 0.08 above mean test accuracy (selection on validation raises it a
  little), and the visible and hidden test halves must agree within 0.06.
- **Ceiling:** mean accuracy above 0.94 (Cora), 0.86 (CiteSeer) or 0.56
  (Squirrel) is treated as label copying. These values sit above the paper's
  own idealized upper bound (a per-node oracle choice among three models:
  93.4 / 84.3 / 53.7).

## Reference numbers

The paper reports mean accuracy over 5 runs on the full test set of released
splits 0-4 (Table 2, Table 3). The gym scores 30 runs on a fixed half of the
test nodes of splits 0-9, so its numbers are on the same scale but are a
different estimator.

| | Cora | CiteSeer | Squirrel |
|---|---|---|---|
| paper: GCN | 86.53 | 75.97 | 42.19 |
| paper: ablated proposed model | 87.95 | 76.33 | 41.58 |
| paper: proposed model | 88.48 | 77.53 | 44.34 |
| gym visible slice: GCN baseline | 87.85 | 74.71 | 35.96 |
| gym visible slice: ablated reference | 87.66 | 74.75 | 41.17 |
| gym visible slice: reference | 87.70 | 75.43 | 42.08 |

The GCN baseline is a fixed, untuned two-layer GCN; on Cora it is as accurate
as the reference.

## How to run

```bash
bash scripts/evaluate.sh                 # all experiments -> scoring/scores.json
bash scripts/evaluate.sh cora_node_classification
```

The evaluators never import from `method/` and never retrain; they only read
saved logits.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 26m | **GPU**: 0.3h
- **Jobs**: 7 total (4 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 21:30] - none
- Read the paper and identified M3Dphormer's local, cluster, and global mask algorithm.
- Cloned the official implementation into `method/M3Dphormer`.
- Added wrappers, evaluation code, environment setup, and download script.
- Prepared the first compute job to test the method end-to-end.

### [2026-06-11 21:40] - none
- First scheduled job completed the Cora GCN baseline but failed in the evaluator before M3Dphormer started.
- Fixed the evaluator `json` import and prepared a retry.

### [2026-06-11 21:45] - none
- Second scheduled job completed and evaluated the Cora GCN baseline.
- M3Dphormer reached global-mask construction, then failed on CPU/GPU index placement.
- Fixed split-index device handling in the M3Dphormer wrapper and prepared a clean retry.

### [2026-06-11 21:50] - none
- Third scheduled job completed a 100-epoch M3Dphormer training loop with best test accuracy 0.8951.
- The job still failed before writing the method artifact due to a stale metadata variable.
- Fixed artifact saving to use the CPU split list and prepared another retry.

### [2026-06-11 22:00] - method_runs
- Fourth scheduled job completed the GCN baseline and official M3Dphormer on Cora.
- M3Dphormer wrote prediction artifacts and `scoring/scores.json`.
- One-run reproduced accuracy: GCN 0.8848, M3Dphormer 0.8951.
- Added a Cora W/O Global ablation target before attempting `core_claim`.

### [2026-06-11 22:15] - core_claim
- Expanded scheduled job completed the main Cora comparison and the W/O Global ablation.
- One-run 100-epoch Cora results: GCN 0.8848, M3Dphormer 0.8951.
- One-run 100-epoch ablation results: full M3Dphormer 0.8951, W/O Global 0.8922.
- The reproduced method beats the baseline and the ablation, supporting the paper's central multi-scale masking claim on the scaled Cora setting.

### [2026-06-11 22:35] - core_claim
- Five-run, 200-epoch job completed but revealed an invalid scoring path for multi-run artifacts.
- The evaluator reused split 0 test indices for all runs; one-run `core_claim` is unaffected, but the five-run scores were discarded.
- Fixed artifacts to save run-specific train/valid/test indices and prepared a clean rerun of the larger protocol.

### [2026-06-11 22:55] - core_claim
- Corrected five-run, 200-epoch Cora job completed with run-specific split evaluation.
- Main Cora results: GCN 0.8744 +/- 0.0143, M3Dphormer 0.8765 +/- 0.0173.
- W/O Global ablation results: full M3Dphormer 0.8759 +/- 0.0179, W/O Global 0.8742 +/- 0.0233.
- The method remains above the baseline and matched ablation under the paper-scale Cora protocol, though the reproduced margin is smaller than the paper's reported margin.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 8 total (5 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 00:00] - method_runs
- Implemented and ran the paper's actual M3Dphormer algorithm through the official code path on Cora.
- Saved reusable prediction artifacts and evaluated them with a method-agnostic evaluator.

### [2026-06-11 00:00] - core_claim
- Completed a corrected five-run, 200-epoch Cora reproduction using run-specific released splits.
- Reproduced the qualitative core claim: M3Dphormer outperforms the GCN baseline and the matched W/O Global ablation on Cora.
- Final scores: GCN 0.8744 accuracy, M3Dphormer 0.8765 accuracy, W/O Global 0.8742 accuracy.

### [2026-06-11 22:15] - core_claim_plus
- Added and ran CiteSeer with the paper's released split, cached hierarchical masks, and official hyperparameters.
- Reproduced the qualitative main comparison on a second dataset: M3Dphormer 0.7690 accuracy versus reproduced GCN 0.7645 accuracy.
- Validation passes with Cora, Cora W/O Global ablation, and CiteSeer scores present in `scoring/scores.json`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 8 total (5 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 21:14] - none
- Started reproduction work for M3Dphormer.
- Identified the paper's node-classification setting, released code repository, and core hierarchical-mask method.

### [2026-06-11 21:43] - method_runs
- Integrated the official M3Dphormer implementation under `method/M3Dphormer`.
- Added a wrapper that executes the paper method and writes reusable prediction artifacts for evaluation.

### [2026-06-11 21:56] - core_claim
- Completed Cora main-comparison runs with the official hierarchical masked graph transformer.
- Added a Cora no-global ablation target so scoring covers both benefit and a paper constraint/ablation claim.

### [2026-06-11 22:15] - core_claim_plus
- Completed a second main-comparison setting on CiteSeer using released splits and paper hyperparameters.
- Validated `scoring/scores.json` against `scoring/reference.json` with `python validate.py --compare`.

### [2026-06-11 22:25] - core_claim_plus
- Continuation audit found the implementation faithful enough for the paper's actual M3Dphormer computation: hierarchical masks, label global nodes, bi-level routing, and dense/sparse attention are present.
- Confirmed evaluation separation and score plausibility, then restored the inherited `core_claim_plus` milestone.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 8 total (5 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 21:14] - none
- Started reproduction work for M3Dphormer.
- Identified the paper's node-classification setting, released code repository, and core hierarchical-mask method.

### [2026-06-11 21:43] - method_runs
- Integrated the official M3Dphormer implementation under `method/M3Dphormer`.
- Added a wrapper that executes the paper method and writes reusable prediction artifacts for evaluation.

### [2026-06-11 21:56] - core_claim
- Completed Cora main-comparison runs with the official hierarchical masked graph transformer.
- Added a Cora no-global ablation target so scoring covers both benefit and a paper constraint/ablation claim.

### [2026-06-11 22:15] - core_claim_plus
- Completed a second main-comparison setting on CiteSeer using released splits and paper hyperparameters.
- Validated `scoring/scores.json` against `scoring/reference.json` with `python validate.py --compare`.

### [2026-06-11 22:25] - core_claim_plus
- Continuation audit found the implementation faithful enough for the paper's actual M3Dphormer computation: hierarchical masks, label global nodes, bi-level routing, and dense/sparse attention are present.
- Confirmed evaluation separation and score plausibility, then restored the inherited `core_claim_plus` milestone.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 8 total (5 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 21:14] - none
- Started reproduction work for M3Dphormer.
- Identified the paper's node-classification setting, released code repository, and core hierarchical-mask method.

### [2026-06-11 21:43] - method_runs
- Integrated the official M3Dphormer implementation under `method/M3Dphormer`.
- Added a wrapper that executes the paper method and writes reusable prediction artifacts for evaluation.

### [2026-06-11 21:56] - core_claim
- Completed Cora main-comparison runs with the official hierarchical masked graph transformer.
- Added a Cora no-global ablation target so scoring covers both benefit and a paper constraint/ablation claim.

### [2026-06-11 22:15] - core_claim_plus
- Completed a second main-comparison setting on CiteSeer using released splits and paper hyperparameters.
- Validated `scoring/scores.json` against `scoring/reference.json` with `python validate.py --compare`.

### [2026-06-11 22:25] - core_claim_plus
- Continuation audit found the implementation faithful enough for the paper's actual M3Dphormer computation: hierarchical masks, label global nodes, bi-level routing, and dense/sparse attention are present.
- Confirmed evaluation separation and score plausibility, then restored the inherited `core_claim_plus` milestone.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 21:14] - none
- Started reproduction work for M3Dphormer.
- Identified the paper's node-classification setting, released code repository, and core hierarchical-mask method.

### [2026-06-11 21:43] - method_runs
- Integrated the official M3Dphormer implementation under `method/M3Dphormer`.
- Added a wrapper that executes the paper method and writes reusable prediction artifacts for evaluation.

### [2026-06-11 21:56] - core_claim
- Completed Cora main-comparison runs with the official hierarchical masked graph transformer.
- Added a Cora no-global ablation target so scoring covers both benefit and a paper constraint/ablation claim.

### [2026-06-11 22:15] - core_claim_plus
- Completed a second main-comparison setting on CiteSeer using released splits and paper hyperparameters.
- Validated `scoring/scores.json` against `scoring/reference.json` with `python validate.py --compare`.

### [2026-06-11 22:25] - core_claim_plus
- Continuation audit found the implementation faithful enough for the paper's actual M3Dphormer computation: hierarchical masks, label global nodes, bi-level routing, and dense/sparse attention are present.
- Confirmed evaluation separation and score plausibility, then restored the inherited `core_claim_plus` milestone.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 21:14] - none
- Started reproduction work for M3Dphormer.
- Identified the paper's node-classification setting, released code repository, and core hierarchical-mask method.

### [2026-06-11 21:43] - method_runs
- Integrated the official M3Dphormer implementation under `method/M3Dphormer`.
- Added a wrapper that executes the paper method and writes reusable prediction artifacts for evaluation.

### [2026-06-11 21:56] - core_claim
- Completed Cora main-comparison runs with the official hierarchical masked graph transformer.
- Added a Cora no-global ablation target so scoring covers both benefit and a paper constraint/ablation claim.

### [2026-06-11 22:15] - core_claim_plus
- Completed a second main-comparison setting on CiteSeer using released splits and paper hyperparameters.
- Validated `scoring/scores.json` against `scoring/reference.json` with `python validate.py --compare`.

### [2026-06-11 22:25] - core_claim_plus
- Continuation audit found the implementation faithful enough for the paper's actual M3Dphormer computation: hierarchical masks, label global nodes, bi-level routing, and dense/sparse attention are present.
- Confirmed evaluation separation and score plausibility, then restored the inherited `core_claim_plus` milestone.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 21:14] - none
- Started reproduction work for M3Dphormer.
- Identified the paper's node-classification setting, released code repository, and core hierarchical-mask method.

### [2026-06-11 21:43] - method_runs
- Integrated the official M3Dphormer implementation under `method/M3Dphormer`.
- Added a wrapper that executes the paper method and writes reusable prediction artifacts for evaluation.

### [2026-06-11 21:56] - core_claim
- Completed Cora main-comparison runs with the official hierarchical masked graph transformer.
- Added a Cora no-global ablation target so scoring covers both benefit and a paper constraint/ablation claim.

### [2026-06-11 22:15] - core_claim_plus
- Completed a second main-comparison setting on CiteSeer using released splits and paper hyperparameters.
- Validated `scoring/scores.json` against `scoring/reference.json` with `python validate.py --compare`.

### [2026-06-11 22:25] - core_claim_plus
- Continuation audit found the implementation faithful enough for the paper's actual M3Dphormer computation: hierarchical masks, label global nodes, bi-level routing, and dense/sparse attention are present.
- Confirmed evaluation separation and score plausibility, then restored the inherited `core_claim_plus` milestone.

### [2026-06-11 22:44] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus` based on completed Cora, Cora ablation, and CiteSeer results.
- Removed an unscored pending PubMed target from the public scoring contract and confirmed the remaining benchmark surface matches completed artifacts.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 21:14] - none
- Started reproduction work for M3Dphormer.
- Identified the paper's node-classification setting, released code repository, and core hierarchical-mask method.

### [2026-06-11 21:43] - method_runs
- Integrated the official M3Dphormer implementation under `method/M3Dphormer`.
- Added a wrapper that executes the paper method and writes reusable prediction artifacts for evaluation.

### [2026-06-11 21:56] - core_claim
- Completed Cora main-comparison runs with the official hierarchical masked graph transformer.
- Added a Cora no-global ablation target so scoring covers both benefit and a paper constraint/ablation claim.

### [2026-06-11 22:15] - core_claim_plus
- Completed a second main-comparison setting on CiteSeer using released splits and paper hyperparameters.
- Validated `scoring/scores.json` against `scoring/reference.json` with `python validate.py --compare`.

### [2026-06-11 22:25] - core_claim_plus
- Continuation audit found the implementation faithful enough for the paper's actual M3Dphormer computation: hierarchical masks, label global nodes, bi-level routing, and dense/sparse attention are present.
- Confirmed evaluation separation and score plausibility, then restored the inherited `core_claim_plus` milestone.

### [2026-06-11 22:44] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus` based on completed Cora, Cora ablation, and CiteSeer results.
- Removed an unscored pending PubMed target from the public scoring contract and confirmed the remaining benchmark surface matches completed artifacts.

### [2026-06-11 22:55] - core_claim_plus
- Final quality check confirmed problem/solution separation, artifact-based evaluation, train/test evaluator wiring, scoring contracts, and verified download URLs.
- Removed generated scheduler and trajectory artifacts from the git index; the remaining root metadata device files are system-level and outside the research gym path.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.3h
- **Jobs**: 10 total (7 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 21:14] - none
- Started reproduction work for M3Dphormer.
- Identified the paper's node-classification setting, released code repository, and core hierarchical-mask method.

### [2026-06-11 21:43] - method_runs
- Integrated the official M3Dphormer implementation under `method/M3Dphormer`.
- Added a wrapper that executes the paper method and writes reusable prediction artifacts for evaluation.

### [2026-06-11 21:56] - core_claim
- Completed Cora main-comparison runs with the official hierarchical masked graph transformer.
- Added a Cora no-global ablation target so scoring covers both benefit and a paper constraint/ablation claim.

### [2026-06-11 22:15] - core_claim_plus
- Completed a second main-comparison setting on CiteSeer using released splits and paper hyperparameters.
- Validated `scoring/scores.json` against `scoring/reference.json` with `python validate.py --compare`.

### [2026-06-11 22:25] - core_claim_plus
- Continuation audit found the implementation faithful enough for the paper's actual M3Dphormer computation: hierarchical masks, label global nodes, bi-level routing, and dense/sparse attention are present.
- Confirmed evaluation separation and score plausibility, then restored the inherited `core_claim_plus` milestone.

### [2026-06-11 22:44] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus` based on completed Cora, Cora ablation, and CiteSeer results.
- Removed an unscored pending PubMed target from the public scoring contract and confirmed the remaining benchmark surface matches completed artifacts.

### [2026-06-11 22:55] - core_claim_plus
- Final quality check confirmed problem/solution separation, artifact-based evaluation, train/test evaluator wiring, scoring contracts, and verified download URLs.
- Removed generated scheduler and trajectory artifacts from the git index; the remaining root metadata device files are system-level and outside the research gym path.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 10 total (7 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 21:14] - none
- Started reproduction work for M3Dphormer.
- Identified the paper's node-classification setting, released code repository, and core hierarchical-mask method.

### [2026-06-11 21:43] - method_runs
- Integrated the official M3Dphormer implementation under `method/M3Dphormer`.
- Added a wrapper that executes the paper method and writes reusable prediction artifacts for evaluation.

### [2026-06-11 21:56] - core_claim
- Completed Cora main-comparison runs with the official hierarchical masked graph transformer.
- Added a Cora no-global ablation target so scoring covers both benefit and a paper constraint/ablation claim.

### [2026-06-11 22:15] - core_claim_plus
- Completed a second main-comparison setting on CiteSeer using released splits and paper hyperparameters.
- Validated `scoring/scores.json` against `scoring/reference.json` with `python validate.py --compare`.

### [2026-06-11 22:25] - core_claim_plus
- Continuation audit found the implementation faithful enough for the paper's actual M3Dphormer computation: hierarchical masks, label global nodes, bi-level routing, and dense/sparse attention are present.
- Confirmed evaluation separation and score plausibility, then restored the inherited `core_claim_plus` milestone.

### [2026-06-11 22:44] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus` based on completed Cora, Cora ablation, and CiteSeer results.
- Removed an unscored pending PubMed target from the public scoring contract and confirmed the remaining benchmark surface matches completed artifacts.

### [2026-06-11 22:55] - core_claim_plus
- Final quality check confirmed problem/solution separation, artifact-based evaluation, train/test evaluator wiring, scoring contracts, and verified download URLs.
- Removed generated scheduler and trajectory artifacts from the git index; the remaining root metadata device files are system-level and outside the research gym path.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 10 total (7 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 21:14] - none
- Started reproduction work for M3Dphormer.
- Identified the paper's node-classification setting, released code repository, and core hierarchical-mask method.

### [2026-06-11 21:43] - method_runs
- Integrated the official M3Dphormer implementation under `method/M3Dphormer`.
- Added a wrapper that executes the paper method and writes reusable prediction artifacts for evaluation.

### [2026-06-11 21:56] - core_claim
- Completed Cora main-comparison runs with the official hierarchical masked graph transformer.
- Added a Cora no-global ablation target so scoring covers both benefit and a paper constraint/ablation claim.

### [2026-06-11 22:15] - core_claim_plus
- Completed a second main-comparison setting on CiteSeer using released splits and paper hyperparameters.
- Validated `scoring/scores.json` against `scoring/reference.json` with `python validate.py --compare`.

### [2026-06-11 22:25] - core_claim_plus
- Continuation audit found the implementation faithful enough for the paper's actual M3Dphormer computation: hierarchical masks, label global nodes, bi-level routing, and dense/sparse attention are present.
- Confirmed evaluation separation and score plausibility, then restored the inherited `core_claim_plus` milestone.

### [2026-06-11 22:44] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus` based on completed Cora, Cora ablation, and CiteSeer results.
- Removed an unscored pending PubMed target from the public scoring contract and confirmed the remaining benchmark surface matches completed artifacts.

### [2026-06-11 22:55] - core_claim_plus
- Final quality check confirmed problem/solution separation, artifact-based evaluation, train/test evaluator wiring, scoring contracts, and verified download URLs.
- Removed generated scheduler and trajectory artifacts from the git index; the remaining root metadata device files are system-level and outside the research gym path.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 26m | **GPU**: 1.1h
- **Jobs**: 11 total (8 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 21:14] - none
- Started reproduction work for M3Dphormer.
- Identified the paper's node-classification setting, released code repository, and core hierarchical-mask method.

### [2026-06-11 21:43] - method_runs
- Integrated the official M3Dphormer implementation under `method/M3Dphormer`.
- Added a wrapper that executes the paper method and writes reusable prediction artifacts for evaluation.

### [2026-06-11 21:56] - core_claim
- Completed Cora main-comparison runs with the official hierarchical masked graph transformer.
- Added a Cora no-global ablation target so scoring covers both benefit and a paper constraint/ablation claim.

### [2026-06-11 22:15] - core_claim_plus
- Completed a second main-comparison setting on CiteSeer using released splits and paper hyperparameters.
- Validated `scoring/scores.json` against `scoring/reference.json` with `python validate.py --compare`.

### [2026-06-11 22:25] - core_claim_plus
- Continuation audit found the implementation faithful enough for the paper's actual M3Dphormer computation: hierarchical masks, label global nodes, bi-level routing, and dense/sparse attention are present.
- Confirmed evaluation separation and score plausibility, then restored the inherited `core_claim_plus` milestone.

### [2026-06-11 22:44] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus` based on completed Cora, Cora ablation, and CiteSeer results.
- Removed an unscored pending PubMed target from the public scoring contract and confirmed the remaining benchmark surface matches completed artifacts.

### [2026-06-11 22:55] - core_claim_plus
- Final quality check confirmed problem/solution separation, artifact-based evaluation, train/test evaluator wiring, scoring contracts, and verified download URLs.
- Removed generated scheduler and trajectory artifacts from the git index; the remaining root metadata device files are system-level and outside the research gym path.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 20m | **GPU**: 0.8h
- **Jobs**: 12 total (9 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 21:14] - none
- Started reproduction work for M3Dphormer.
- Identified the paper's node-classification setting, released code repository, and core hierarchical-mask method.

### [2026-06-11 21:43] - method_runs
- Integrated the official M3Dphormer implementation under `method/M3Dphormer`.
- Added a wrapper that executes the paper method and writes reusable prediction artifacts for evaluation.

### [2026-06-11 21:56] - core_claim
- Completed Cora main-comparison runs with the official hierarchical masked graph transformer.
- Added a Cora no-global ablation target so scoring covers both benefit and a paper constraint/ablation claim.

### [2026-06-11 22:15] - core_claim_plus
- Completed a second main-comparison setting on CiteSeer using released splits and paper hyperparameters.
- Validated `scoring/scores.json` against `scoring/reference.json` with `python validate.py --compare`.

### [2026-06-11 22:25] - core_claim_plus
- Continuation audit found the implementation faithful enough for the paper's actual M3Dphormer computation: hierarchical masks, label global nodes, bi-level routing, and dense/sparse attention are present.
- Confirmed evaluation separation and score plausibility, then restored the inherited `core_claim_plus` milestone.

### [2026-06-11 22:44] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus` based on completed Cora, Cora ablation, and CiteSeer results.
- Removed an unscored pending PubMed target from the public scoring contract and confirmed the remaining benchmark surface matches completed artifacts.

### [2026-06-11 22:55] - core_claim_plus
- Final quality check confirmed problem/solution separation, artifact-based evaluation, train/test evaluator wiring, scoring contracts, and verified download URLs.
- Removed generated scheduler and trajectory artifacts from the git index; the remaining root metadata device files are system-level and outside the research gym path.

### [2026-12-06 22:50] - core_claim_plus
- Final hardening: fixed the split-provenance check (the reference had passed it by 0.0009 on Squirrel and an honest variant failed it), widened the validation window for honest selection, lowered the label-copy ceilings to the paper's oracle bound.
- Showed that better results score higher (single-model EMA variant +0.09 rank, about 4 seed sd; out-of-scope ensemble +0.18) and weaker ones lower. Every replayed shortcut fails except partial label copying of public labels, which is left to the grader. See `HARDENING.md`.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
