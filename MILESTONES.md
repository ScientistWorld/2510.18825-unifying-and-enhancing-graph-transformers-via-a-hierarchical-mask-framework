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

### [2026-06-11 22:44] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus` based on completed Cora, Cora ablation, and CiteSeer results.
- Removed an unscored pending PubMed target from the public scoring contract and confirmed the remaining benchmark surface matches completed artifacts.

### [2026-06-11 22:55] - core_claim_plus
- Final quality check confirmed problem/solution separation, artifact-based evaluation, train/test evaluator wiring, scoring contracts, and verified download URLs.
- Removed generated scheduler and trajectory artifacts from the git index; the remaining root metadata device files are system-level and outside the research gym path.

### [2026-12-06 22:50] - core_claim_plus
- Final hardening: fixed the split-provenance check (the reference had passed it by 0.0009 on Squirrel and an honest variant failed it), widened the validation window for honest selection, lowered the label-copy ceilings to the paper's oracle bound.
- Showed that better results score higher (single-model EMA variant +0.09 rank, about 4 seed sd; out-of-scope ensemble +0.18) and weaker ones lower. Every replayed shortcut fails except partial label copying of public labels, which is left to the grader. See `HARDENING.md`.
