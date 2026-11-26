# Overview

**Paper ID:** 2506.23881

**Title:** Spurious-Aware Prototype Refinement for Reliable Out-of-Distribution Detection

**Domain:** Computer vision / out-of-distribution detection

The paper proposes SPROD, a post-hoc OOD detector for settings where ID data contains spurious correlations. It refines class prototypes into subgroup prototypes using misclassification patterns in the training embeddings, then scores test samples by nearest-prototype distance. This workspace implements the SPROD algorithm and evaluates it on a controlled SP-OOD feature benchmark with AUROC, FPR@95, AUPR-IN, and ID accuracy.

The validated reproduction reaches `core_claim_plus` on two controlled feature-space settings. The default setting shows SPROD improving AUROC from 80.52 to 100.00 over the initial-prototype baseline; the harder setting improves AUROC from 56.85 to 92.55 while preserving ID accuracy.

---

# Problem

Detect out-of-distribution inputs when in-distribution training data contains spurious correlations. The ID task is supervised classification: each training sample has an input embedding and a class label. The detector must assign higher ID scores to held-out ID samples than to SP-OOD samples, which share spurious attributes with ID data but do not contain an ID class core feature.

The reusable benchmark in this workspace uses a controlled feature-space dataset with class-core, spurious, and irrelevant components. It preserves the SP-OOD challenge while avoiding unavailable large image assets.

## Success Criteria

A successful method separates ID from SP-OOD samples with high AUROC and low FPR@95 while maintaining ID classification accuracy. Improvements should come from handling spurious correlations, not from using SP-OOD labels during training or changing the benchmark distribution.

---

# Method

SPROD is a post-hoc prototype refinement method. It first normalizes feature embeddings and computes one mean prototype per ID class. It then classifies the training samples by nearest initial prototype. For each true class, correctly classified samples form one group prototype and samples misclassified as each other class form additional group prototypes. Finally, samples within each true class are reassigned to their nearest class-specific group prototype, and the group prototypes are refit once.

At inference, the sample is normalized and compared to every refined group prototype. The predicted class is the label of the nearest prototype. The OOD score is the negative distance to the nearest refined prototype, so larger values indicate more ID-like samples.

This implementation follows the paper's three stages exactly at feature level. The first runnable benchmark uses synthetic embeddings generated from class-core, spurious, and irrelevant components because the Waterbirds/CUB/Places image assets are not present in the workspace.

## Main Claims

The primary claim reproduced here is that classification-aware group prototype refinement improves SP-OOD detection while preserving ID classification utility. The paper also reports broader image-backbone and scoring-mechanism studies; those are documented as remaining work rather than claimed reproduced.

---

# Evaluation

Evaluation reads prediction artifacts from `outputs/*/predictions.csv`. It does not import or execute code from `method/`.

Required columns are `split`, `label`, `pred`, and `score`. `split=id_test` is ID and `split=sp_ood` is OOD. Higher `score` must mean more ID-like.

Metrics:

- `auroc`: ROC AUC for separating ID from SP-OOD, reported as percent.
- `fpr95`: OOD false positive rate when 95% of ID samples are accepted, reported as percent.
- `aupr_in`: average precision with ID as the positive class, reported as percent.
- `id_accuracy`: classification accuracy on ID test samples, a constraint metric that prevents improving OOD detection by destroying ID utility.
- `worst_group_id_accuracy`: the lowest ID classification accuracy across label and spurious-group strata.
- `id_group_accuracy_gap`: the difference between best and worst ID stratum accuracy.
- `score_effect_size`: standardized separation between ID and SP-OOD score distributions.

## Protocol

Run `scripts/reproduce.sh` to regenerate the controlled datasets, baseline outputs, method outputs, and `scoring/scores.json`. Future methods can instead write compatible prediction CSVs under `outputs/` and call `scripts/evaluate.sh` directly.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:31] - core_claim_plus
- Packaged job `5ce3fb2b-0f1` completed with exit code 0.
- The strict `scripts/run.sh` path regenerated all controlled-benchmark outputs.
- `python validate.py --compare` passed in the container, confirming the reusable environment remains valid at `core_claim_plus`.

### [2026-06-05 08:18] - core_claim_plus
- Implemented SPROD's three-stage post-hoc prototype refinement on normalized feature embeddings.
- Validated the controlled SP-OOD benchmark and a harder controlled variant through `scripts/reproduce.sh`.
- `python validate.py --compare` passes, with both benefit metrics (`auroc`, `fpr95`, `aupr_in`) and the ID-accuracy constraint reported in `scoring/scores.json`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:39] - core_claim_plus
- Audited the inherited workspace and confirmed that `method/` implements SPROD's actual prototype-refinement computation rather than a surrogate.
- Reviewed the packaged CPU validation job `9c3d68fa-036`; it exited with code 0 and regenerated both scored experiments.
- Confirmed `scripts/run.sh` and `python validate.py --compare` pass in the container with method-independent evaluation and clean separation checks.

### [2026-06-05 08:30] - core_claim_plus
- Implemented SPROD's three-stage prototype refinement and a method-independent evaluator.
- Validated the default controlled SP-OOD benchmark in a packaged CPU job: SPROD AUROC 100.00 vs. initial prototype AUROC 80.52.
- Validated a harder controlled SP-OOD setting in a packaged CPU job: SPROD AUROC 92.55 vs. initial prototype AUROC 56.85.
- `python validate.py --compare` passed in the container for the integrated reproduction.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:39] - core_claim_plus
- Audited the inherited workspace and confirmed that `method/` implements SPROD's actual prototype-refinement computation rather than a surrogate.
- Reviewed the packaged CPU validation job `9c3d68fa-036`; it exited with code 0 and regenerated both scored experiments.
- Confirmed `scripts/run.sh` and `python validate.py --compare` pass in the container with method-independent evaluation and clean separation checks.

### [2026-06-05 08:30] - core_claim_plus
- Implemented SPROD's three-stage prototype refinement and a method-independent evaluator.
- Validated the default controlled SP-OOD benchmark in a packaged CPU job: SPROD AUROC 100.00 vs. initial prototype AUROC 80.52.
- Validated a harder controlled SP-OOD setting in a packaged CPU job: SPROD AUROC 92.55 vs. initial prototype AUROC 56.85.
- `python validate.py --compare` passed in the container for the integrated reproduction.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:39] - core_claim_plus
- Audited the inherited workspace and confirmed that `method/` implements SPROD's actual prototype-refinement computation rather than a surrogate.
- Reviewed the packaged CPU validation job `9c3d68fa-036`; it exited with code 0 and regenerated both scored experiments.
- Confirmed `scripts/run.sh` and `python validate.py --compare` pass in the container with method-independent evaluation and clean separation checks.

### [2026-06-05 08:30] - core_claim_plus
- Implemented SPROD's three-stage prototype refinement and a method-independent evaluator.
- Validated the default controlled SP-OOD benchmark in a packaged CPU job: SPROD AUROC 100.00 vs. initial prototype AUROC 80.52.
- Validated a harder controlled SP-OOD setting in a packaged CPU job: SPROD AUROC 92.55 vs. initial prototype AUROC 56.85.
- `python validate.py --compare` passed in the container for the integrated reproduction.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:39] - core_claim_plus
- Audited the inherited workspace and confirmed that `method/` implements SPROD's actual prototype-refinement computation rather than a surrogate.
- Reviewed the packaged CPU validation job `9c3d68fa-036`; it exited with code 0 and regenerated both scored experiments.
- Confirmed `scripts/run.sh` and `python validate.py --compare` pass in the container with method-independent evaluation and clean separation checks.

### [2026-06-05 08:30] - core_claim_plus
- Implemented SPROD's three-stage prototype refinement and a method-independent evaluator.
- Validated the default controlled SP-OOD benchmark in a packaged CPU job: SPROD AUROC 100.00 vs. initial prototype AUROC 80.52.
- Validated a harder controlled SP-OOD setting in a packaged CPU job: SPROD AUROC 92.55 vs. initial prototype AUROC 56.85.
- `python validate.py --compare` passed in the container for the integrated reproduction.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:39] - core_claim_plus
- Audited the inherited workspace and confirmed that `method/` implements SPROD's actual prototype-refinement computation rather than a surrogate.
- Reviewed the packaged CPU validation job `9c3d68fa-036`; it exited with code 0 and regenerated both scored experiments.
- Confirmed `scripts/run.sh` and `python validate.py --compare` pass in the container with method-independent evaluation and clean separation checks.

### [2026-06-05 08:30] - core_claim_plus
- Implemented SPROD's three-stage prototype refinement and a method-independent evaluator.
- Validated the default controlled SP-OOD benchmark in a packaged CPU job: SPROD AUROC 100.00 vs. initial prototype AUROC 80.52.
- Validated a harder controlled SP-OOD setting in a packaged CPU job: SPROD AUROC 92.55 vs. initial prototype AUROC 56.85.
- `python validate.py --compare` passed in the container for the integrated reproduction.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:39] - core_claim_plus
- Audited the inherited workspace and confirmed that `method/` implements SPROD's actual prototype-refinement computation rather than a surrogate.
- Reviewed the packaged CPU validation job `9c3d68fa-036`; it exited with code 0 and regenerated both scored experiments.
- Confirmed `scripts/run.sh` and `python validate.py --compare` pass in the container with method-independent evaluation and clean separation checks.

### [2026-06-05 08:30] - core_claim_plus
- Implemented SPROD's three-stage prototype refinement and a method-independent evaluator.
- Validated the default controlled SP-OOD benchmark in a packaged CPU job: SPROD AUROC 100.00 vs. initial prototype AUROC 80.52.
- Validated a harder controlled SP-OOD setting in a packaged CPU job: SPROD AUROC 92.55 vs. initial prototype AUROC 56.85.
- `python validate.py --compare` passed in the container for the integrated reproduction.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:39] - core_claim_plus
- Audited the inherited workspace and confirmed that `method/` implements SPROD's actual prototype-refinement computation rather than a surrogate.
- Reviewed the packaged CPU validation job `9c3d68fa-036`; it exited with code 0 and regenerated both scored experiments.
- Confirmed `scripts/run.sh` and `python validate.py --compare` pass in the container with method-independent evaluation and clean separation checks.

### [2026-06-05 08:30] - core_claim_plus
- Implemented SPROD's three-stage prototype refinement and a method-independent evaluator.
- Validated the default controlled SP-OOD benchmark in a packaged CPU job: SPROD AUROC 100.00 vs. initial prototype AUROC 80.52.
- Validated a harder controlled SP-OOD setting in a packaged CPU job: SPROD AUROC 92.55 vs. initial prototype AUROC 56.85.
- `python validate.py --compare` passed in the container for the integrated reproduction.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:39] - core_claim_plus
- Audited the inherited workspace and confirmed that `method/` implements SPROD's actual prototype-refinement computation rather than a surrogate.
- Reviewed the packaged CPU validation job `9c3d68fa-036`; it exited with code 0 and regenerated both scored experiments.
- Confirmed `scripts/run.sh` and `python validate.py --compare` pass in the container with method-independent evaluation and clean separation checks.

### [2026-06-05 08:30] - core_claim_plus
- Implemented SPROD's three-stage prototype refinement and a method-independent evaluator.
- Validated the default controlled SP-OOD benchmark in a packaged CPU job: SPROD AUROC 100.00 vs. initial prototype AUROC 80.52.
- Validated a harder controlled SP-OOD setting in a packaged CPU job: SPROD AUROC 92.55 vs. initial prototype AUROC 56.85.
- `python validate.py --compare` passed in the container for the integrated reproduction.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 21m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
