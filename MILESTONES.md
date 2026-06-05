# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-05 08:10] - none
- Read the SPROD paper and extracted the three-stage prototype refinement algorithm.
- Implemented a feature-level SPROD reproduction and evaluation harness.

### [2026-06-05 08:32] - method_runs
- SPROD executes end-to-end locally on the controlled SP-OOD feature benchmark.
- Local smoke test produced prediction artifacts and `scoring/scores.json`.

### [2026-06-05 09:05] - method_runs
- Audited the continuation workspace.
- Confirmed the method implementation is SPROD rather than a surrogate.
- Fixed stale shell-script template commands and clarified scoring documentation before submitting a packaged-environment job.

### [2026-06-05 09:18] - core_claim
- Job `540dac2e-6d5` ran `scripts/run.sh` successfully in the packaged CPU environment.
- SPROD improved over the initial-prototype baseline on the controlled SP-OOD benchmark: AUROC 100.00 vs 80.52 and FPR@95 0.00 vs 73.83, while maintaining ID accuracy 100.00 vs 67.92.
- Added a harder auxiliary synthetic setting for the next job to probe whether this extends beyond the minimum reproduction.
