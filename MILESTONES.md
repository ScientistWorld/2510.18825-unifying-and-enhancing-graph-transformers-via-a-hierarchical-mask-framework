# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 00:00] - method_runs
- Implemented and ran the paper's actual M3Dphormer algorithm through the official code path on Cora.
- Saved reusable prediction artifacts and evaluated them with a method-agnostic evaluator.

### [2026-06-11 00:00] - core_claim
- Completed a corrected five-run, 200-epoch Cora reproduction using run-specific released splits.
- Reproduced the qualitative core claim: M3Dphormer outperforms the GCN baseline and the matched W/O Global ablation on Cora.
- Final scores: GCN 0.8744 accuracy, M3Dphormer 0.8765 accuracy, W/O Global 0.8742 accuracy.

## Stop Justification
- Completed at milestone `core_claim`.
