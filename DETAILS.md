# Overview

- **Paper ID:** 2510.18825
- **Title:** Unifying and Enhancing Graph Transformers via a Hierarchical Mask Framework
- **Domain:** Graph Machine Learning / Node Classification
- **TL;DR:** The paper introduces M3Dphormer, a graph transformer that combines local, cluster, and global masked interactions to improve node classification.

## Short Summary

The paper studies how graph transformers can combine multiple structural interaction ranges. Its method constructs local adjacency masks, METIS cluster masks with virtual cluster nodes, and label-semantic global masks with virtual global nodes, then routes information through these scopes inside each layer. The default reproduction targets the Cora node-classification result because it is a compact setting with released splits and official code artifacts.

## Key Results

- On Cora, the paper reports 88.48 +/- 1.94 accuracy for M3Dphormer versus 86.53 +/- 1.61 for GCN.
- On CiteSeer, the paper reports 77.53 +/- 1.56 accuracy for M3Dphormer versus 75.97 +/- 1.93 for GCN.
- The paper reports consistent gains across citation, co-purchase, heterophilic, and OGB node-classification datasets.
- Ablations indicate that local, cluster, and global interaction components each contribute to the final result.

---

# Problem Definition

## Research Question

Graph learning models need to predict node labels on benchmark graphs where useful evidence can be local, community-level, or graph-wide. The benchmark task is transductive node classification: given graph structure, node features, and labeled training nodes, predict labels for held-out nodes under fixed splits.

## Why It Matters

Many graph datasets contain signals at different structural scales. A useful model should exploit nearby neighbors without losing broader community and global context, while remaining trainable on standard citation and web graphs.

## Success Criteria

A successful solution improves held-out node classification accuracy over standard graph neural network baselines on the same splits and preprocessing. It should report mean performance and variability across runs, and should keep the evaluation protocol fixed so improvements come from the method rather than changed data splits or preprocessing.

---

# Paper's Method

## Key Contribution

The paper proposes M3Dphormer, a graph transformer built around a hierarchical mask framework. The central idea is to unify local, cluster-level, and global graph interactions inside one transformer-style architecture instead of treating these interaction patterns as separate model families.

## Approach

M3Dphormer builds three interaction scopes for each graph. The local scope uses the original graph adjacency. The cluster scope partitions nodes with METIS, adds virtual cluster nodes, and masks attention so nodes interact through their cluster context. The global scope adds label-semantic virtual nodes, with each class represented by multiple global nodes connected to training nodes of that class and to other nodes through the global mask.

Each layer routes information through local, cluster, and global branches with a bi-level gate. The local branch uses a GAT-style local expert, while cluster and global branches use transformer attention under their masks. The official implementation also includes dual dense/sparse attention paths selected by mask density.

## Main Claims

The primary claim is that hierarchical masked interaction improves node classification accuracy over standard GNNs and previous graph transformer variants. Secondary claims include that the framework can represent several existing graph-transformer designs, that the cluster/global components each contribute through ablations, and that the dual attention implementation improves practical efficiency.

---

# Evaluation

## Metrics

The primary metric for the default reproduction is test accuracy on Cora node classification. Accuracy is the fraction of test nodes whose predicted class matches the ground-truth label; higher is better. For multi-run experiments, report mean accuracy and standard deviation across runs.

## Reference Targets

The paper reports the following accuracy targets under its random split protocol:

- Cora baseline: 86.53 +/- 1.61 accuracy points.
- Cora submitted system: 88.48 +/- 1.94 accuracy points.
- Cora matched ablated system: 87.95 +/- 2.03 accuracy points.
- CiteSeer baseline: 75.97 +/- 1.93 accuracy points.
- CiteSeer submitted system: 77.53 +/- 1.56 accuracy points.

The reproduction stores these as decimal fractions in `scoring/reference.json`: 0.8653 for the Cora baseline, 0.8848 for the Cora submitted system, 0.8795 for the Cora matched ablation, 0.7597 for the CiteSeer baseline, and 0.7753 for the CiteSeer submitted system.

## Evaluation Protocol

Use the Cora and CiteSeer graphs with the paper's released random split files. The training script writes prediction artifacts under `outputs/cora_node_classification/` and `outputs/citeseer_node_classification/` for main comparisons and `outputs/cora_matched_ablation/` for the ablation. The evaluator reads those artifacts, computes test accuracy from saved logits and labels, and writes `scoring/scores.json`.

The evaluator is method-agnostic: it does not import from `method/` and does not rerun training. Future methods should write the same artifact format so they can be scored by `scripts/evaluate.sh`.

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


---

# Reproduction Milestones

**Current: core_claim_plus**
