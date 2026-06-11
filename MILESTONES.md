# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
