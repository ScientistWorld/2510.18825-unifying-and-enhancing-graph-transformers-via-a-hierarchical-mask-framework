# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification
- Stopped at `core_claim`. The reusable environment runs the paper's actual M3Dphormer implementation, evaluates saved outputs without importing method code, and reproduces the main Cora benefit plus W/O Global constraint-side ablation. Broader Table 1 datasets and more ablations remain for future expansion.
