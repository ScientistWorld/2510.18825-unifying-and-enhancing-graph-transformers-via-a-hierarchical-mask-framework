# Reproduction Milestones

**Current: none**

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

## Stop Justification
- Not stopped. Current workspace is ready for an initial scheduled run.
