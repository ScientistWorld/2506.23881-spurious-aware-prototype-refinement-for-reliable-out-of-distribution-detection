# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-05 08:30] - core_claim_plus
- Implemented SPROD's three-stage prototype refinement and a method-independent evaluator.
- Validated the default controlled SP-OOD benchmark in a packaged CPU job: SPROD AUROC 100.00 vs. initial prototype AUROC 80.52.
- Validated a harder controlled SP-OOD setting in a packaged CPU job: SPROD AUROC 92.55 vs. initial prototype AUROC 56.85.
- `python validate.py --compare` passed in the container for the integrated reproduction.

## Stop Justification
- Completed at milestone `core_claim_plus`.
