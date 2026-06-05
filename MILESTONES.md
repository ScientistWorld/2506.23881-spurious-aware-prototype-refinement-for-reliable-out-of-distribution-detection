# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-05 08:31] - core_claim_plus
- Packaged job `5ce3fb2b-0f1` completed with exit code 0.
- The strict `scripts/run.sh` path regenerated all controlled-benchmark outputs.
- `python validate.py --compare` passed in the container, confirming the reusable environment remains valid at `core_claim_plus`.

### [2026-06-05 08:18] - core_claim_plus
- Implemented SPROD's three-stage post-hoc prototype refinement on normalized feature embeddings.
- Validated the controlled SP-OOD benchmark and a harder controlled variant through `scripts/reproduce.sh`.
- `python validate.py --compare` passes, with both benefit metrics (`auroc`, `fpr95`, `aupr_in`) and the ID-accuracy constraint reported in `scoring/scores.json`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
