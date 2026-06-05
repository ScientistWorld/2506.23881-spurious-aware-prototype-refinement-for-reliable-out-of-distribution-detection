# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-05 08:18] - core_claim_plus
- Implemented SPROD's three-stage post-hoc prototype refinement on normalized feature embeddings.
- Validated the controlled SP-OOD benchmark and a harder controlled variant through `scripts/reproduce.sh`.
- `python validate.py --compare` passes, with both benefit metrics (`auroc`, `fpr95`, `aupr_in`) and the ID-accuracy constraint reported in `scoring/scores.json`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
