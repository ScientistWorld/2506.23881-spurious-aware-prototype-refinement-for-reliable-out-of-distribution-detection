# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-06 08:38] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Tightened method-agnostic scoring documentation and added missing train/test split score artifacts.
- `python validate.py --compare` and `python validate.py --post-design` both pass.

### [2026-06-06 08:32] - core_claim_plus
- Tightened the SPROD implementation to drop empty Stage-3 reassignment groups and retain directed group metadata for the paper's classification-aware minority prototypes.
- Extended evaluation outputs to include subgroup robustness and score-separation metrics promised in `reference.json`.
- Wired `scripts/reproduce.sh` and `scripts/run.sh` to emit active, train-slice, and test-slice score files before validation.

### [2026-06-05 08:39] - core_claim_plus
- Audited the inherited workspace and confirmed that `method/` implements SPROD's actual prototype-refinement computation rather than a surrogate.
- Reviewed the packaged CPU validation job `9c3d68fa-036`; it exited with code 0 and regenerated both scored experiments.
- Confirmed `scripts/run.sh` and `python validate.py --compare` pass in the container with method-independent evaluation and clean separation checks.

### [2026-06-05 08:30] - core_claim_plus
- Implemented SPROD's three-stage prototype refinement and a method-independent evaluator.
- Validated the default controlled SP-OOD benchmark in a packaged CPU job: SPROD AUROC 100.00 vs. initial prototype AUROC 80.52.
- Validated a harder controlled SP-OOD setting in a packaged CPU job: SPROD AUROC 92.55 vs. initial prototype AUROC 56.85.
- `python validate.py --compare` passed in the container for the integrated reproduction.

## Stop Justification
- Completed at milestone `core_claim_plus`.
