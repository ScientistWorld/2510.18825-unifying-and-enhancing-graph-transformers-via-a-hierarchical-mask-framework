# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

### [2026-06-11 22:40] - core_claim_plus
- Added PubMed as a prepared one-run extension target using the paper's official split, cached masks, and hyperparameters.
- Submitted the PubMed baseline and M3Dphormer run as an additional coverage job without claiming a higher milestone before results are available.
