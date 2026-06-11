# Verification Report

## Initial Assessment

The workspace started this final pass at `core_claim_plus`. That milestone is justified: completed artifacts exist for Cora main comparison, Cora matched ablation, and CiteSeer main comparison; the evaluation reads saved prediction artifacts; and `python validate.py --compare` passes.

I reviewed the gym-facing surface for problem/solution separation, scoring incentives, reproducible downloads, train/test evaluator wiring, and root/workspace hygiene.

## Issues Found

- **Minor:** Generated scheduler logs under `jobs/` and raw turn traces under `trajectory/` were tracked even though they are already covered by `.gitignore`.
- **Minor:** Root-level `README.md` and `manifest.json` are tracked in git but are mounted as special device files in this environment. They show as modified and cannot be restored from inside the container because the device nodes are busy. They are system metadata, not part of the research gym code path.

No critical issues were found in method fidelity, scoring, download portability, evaluation independence, or method-agnostic documentation.

## Fixes Applied

- Removed tracked `jobs/` and `trajectory/` artifacts from the git index so generated scheduler state is no longer part of the reusable workspace.
- Verified `scripts/download.sh` is self-contained, contains no `shared/` dependency, and uses URLs that respond successfully with `curl -I -L --max-time 15 --fail`.
- Confirmed no committed method, evaluation, baseline, script, or data code references `shared/`.
- Confirmed `eval/` and `data/` do not import from `method/`; evaluation reads method-produced artifacts rather than rerunning the method.
- Confirmed method-agnostic files (`briefing/problem.md`, `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md`) describe the task and metrics without leaking the paper's implementation.
- Re-ran `python validate.py --compare`; all checks passed.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can build from the reproduced implementation and scores, and from-scratch agents can use the problem definition, data, and evaluator without seeing method-specific details. The benchmark is intentionally partial rather than full-table coverage, but the completed experiments are coherent and reusable.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: coverage is limited to Cora, a Cora matched ablation, and CiteSeer.
