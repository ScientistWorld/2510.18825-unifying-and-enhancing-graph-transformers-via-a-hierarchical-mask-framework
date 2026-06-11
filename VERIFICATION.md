# Verification Report

## Initial Assessment

The workspace had a valid `core_claim_plus` reproduction: completed Cora, Cora ablation, and CiteSeer artifacts supported the paper's main qualitative claim, and `validate.py --compare` had previously passed. The claimed milestone was justified, but the public gym surface had drifted because an uncompleted PubMed target had been added to the scoring/docs/action files.

## Issues Found

- **Critical:** `pubmed_node_classification` appeared in `reference.json`, `TARGETS.md`, `EXPERIMENTS.md`, `scripts/run.sh`, and tracked split data without a corresponding completed entry in `scores.json`.
- **Critical:** Some method-agnostic or method-safe docs exposed implementation details, especially the public research direction and ablation descriptions.
- **Minor:** `reference.json` assigned nonzero coefficients to `macro_f1` and `log_loss`, but the public `scores.json` evaluator emits only `accuracy` and `accuracy_std`.
- **Minor:** The public ablation experiment key exposed a component-specific name.

## Fixes Applied

- Removed the unscored PubMed target from the public scoring contract, scripts, checklist, and tracked data.
- Restored scoring weights over the three completed experiments: Cora main, Cora matched ablation, and CiteSeer main.
- Rewrote method-agnostic docs to describe the problem, evaluation, targets, constraints, and research direction without leaking architecture or component design.
- Renamed the public ablation experiment to `cora_matched_ablation` and moved existing artifacts to the matching output directory.
- Kept hidden train/test `macro_f1` and `log_loss` as zero-weight diagnostics in `reference.json` so validation remains strict without making absent public metrics part of the ranking objective.
- Verified all URLs used by `scripts/download.sh` with `curl -I -L --max-time 15 --fail`.
- Re-ran `python validate.py --compare`; all checks passed.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can build on the implemented method and completed artifacts, while from-scratch agents get a cleaner method-agnostic problem/evaluation surface. The benchmark is not a full reproduction of every paper table, but the completed experiments are coherent and reusable.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: coverage is limited to Cora, a Cora matched ablation, and CiteSeer.
