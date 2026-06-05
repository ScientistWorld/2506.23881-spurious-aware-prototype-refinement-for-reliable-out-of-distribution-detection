# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-06-05 09:28] - core_claim_plus
- Job `89762d08-a34` ran the harder synthetic setting successfully.
- SPROD again improved over the baseline: AUROC 92.55 vs 56.85 and FPR@95 36.83 vs 99.17, while maintaining ID accuracy 99.92 vs 63.33.
- Promoted the hard setting into the standard scoring suite.

### [2026-06-05 09:35] - core_claim_plus
- Job `aeb936ff-079` verified the integrated two-experiment `scripts/reproduce.sh` path.
- `scoring/scores.json` now contains both default and hard synthetic SP-OOD experiments, and `python validate.py --compare` passes inside the container.
- Stopping at `core_claim_plus`: the actual SPROD algorithm is reproduced and validated on two controlled settings; reproducing more paper tables would require adding the full image-feature benchmark.
