# Overview

**Paper ID:** 2506.23881

**Title:** Spurious-Aware Prototype Refinement for Reliable Out-of-Distribution Detection

**Domain:** Computer vision / out-of-distribution detection

The paper proposes SPROD, a post-hoc OOD detector for settings where the ID
training data contains spurious correlations. It refines class prototypes into
group prototypes using the training samples' misclassification pattern and
scores test samples by the distance to the nearest refined prototype.

This gym scores any detector that maps (training embeddings, labels, held-out
embeddings) to per-row ID scores and class predictions, on three settings:
real ResNet-50 Waterbirds features vs Places SP-OOD (the paper's Table 2
setting), leave-2-out bird families on the same features (the paper's
multi-class protocol), and the paper's Appendix-A synthetic feature model. The
hidden test runs the method on held-out instances only the evaluator holds.
Reference (SPROD) on the hidden test: AUROC 98.93 / 64.03 / 96.20; the Stage-1
baseline: 98.75 / 62.21 / 67.36 (see `scoring/reference.json`).

---

# Problem

Detect out-of-distribution (OOD) inputs when the in-distribution (ID) training
data contains spurious correlations.

The ID task is supervised classification on frozen, pretrained feature
embeddings: every training sample is an embedding with a class label. Within
each class most samples share one "spurious" attribute (for example the
background a bird is photographed on), which is predictive of the class during
training but is not what defines it. No group / attribute labels, no OOD
examples and no validation data are given.

At test time the detector receives held-out embeddings and must return, for
every row, (a) an ID score, higher meaning more in-distribution, and (b) a
predicted ID class. The hardest OOD samples are *spurious OOD* (SP-OOD): they
carry the familiar spurious attributes of ID data but none of the class-defining
content (a background without the bird, a bird family never seen in training on
the usual backgrounds). A detector that leans on the spurious attributes accepts
them as ID.

## Settings

- Real image features: frozen ImageNet ResNet-50 (2048-d) embeddings of
  Waterbirds images (land/water birds at 90% bird-background correlation) with
  SP-OOD = Places scenes of the same backgrounds without a bird.
- Real multi-class features: 18 bird families from the same images, with two
  further families held out as SP-OOD (leave-2-out), many held-out pairs.
- Controlled synthetic features (64-d): class-core + spurious + irrelevant
  components, two classes x two spurious attributes at ~90% correlation, SP-OOD
  = unseen cores on familiar spurious attributes.

## Success Criteria

A better method separates held-out ID samples from SP-OOD samples better
(higher AUROC and AUPR-in, lower FPR at 95% ID acceptance) on all three
settings, scores each row independently of the other evaluation rows, and keeps
ID classification at least about as good as a nearest-class-mean classifier.

---

# Method (reference implementation)

SPROD (Spurious-Aware Prototype Refinement, Zohrabi et al. 2025) is a post-hoc,
hyperparameter-free prototype method on frozen embeddings
(`method/sprod.py`, called through `predictors/sprod.sh` -> `method/predict.py`):

1. Stage 1: L2-normalise the training embeddings; one mean prototype per class.
2. Stage 2: classify the training samples with the Stage-1 prototypes; per
   class, the correctly classified samples form one group and the samples
   misclassified as each other class form further groups; one prototype per
   group.
3. Stage 3: reassign every class's samples to the nearest of that class's
   group prototypes and refit the group prototypes once (empty groups dropped).

Inference: the predicted class is the label of the nearest refined prototype;
the OOD score is minus the Euclidean distance to the nearest refined prototype
(generative, distance-based scoring). `predictors/sprod_softmax.sh` is the
paper's scoring ablation (maximum softmax over negative class distances, same
prototypes).

Baselines (`baseline/`): `initial_prototype` (Stage 1 only), `knn` (deep k-NN,
k = 50, majority-vote class), `mds` (Mahalanobis with class means and a shared
covariance on raw embeddings).

## Claims reproduced

- Group-refined prototypes detect SP-OOD better than class prototypes, on real
  Waterbirds features, on leave-2-out bird families and on the synthetic model
  (largest effect on the synthetic model and in ID minority-group accuracy).
- SPROD >= k-NN >> Mahalanobis on Waterbirds and on families, the paper's
  Table 2 ordering.
- Distance scoring beats softmax scoring on Waterbirds (by ~21 AUROC) and on
  the synthetic model; on families softmax is slightly better (the paper
  reports the softmax penalty is smallest on its multi-class benchmarks).

---

# Evaluation

## Interface (how a method is scored)

A method is an executable script `predictors/<name>.sh`, called as

    bash predictors/<name>.sh --train TRAIN.npz --eval EVAL.npz --out OUT.npz

- `TRAIN.npz`: `x` (n, d) float32 embeddings, `y` (n,) int class labels.
- `EVAL.npz`: `x` (m, d) float32 embeddings, rows in random order (no labels).
- `OUT.npz` (written by the method): `score` (m,) finite floats, higher = more
  in-distribution, and `pred` (m,) integer class labels taken from `y`.

The working directory is the workspace root. Every `predictors/*.sh` is scored.
`scripts/evaluate_train.sh` scores them on public development instances
(`scoring/scores_train.json`); the hidden test (`scripts/evaluate_test.sh`,
`scoring/scores_test.json`) calls them the same way on held-out instances that
are not in the workspace you develop in. The evaluator keeps all answers in
memory; the method never sees ID/OOD labels, classes of evaluation rows, or
group labels.

## Experiments (each averaged over its instances)

- `waterbirds_resnet50_sp_ood`: one instance; training = 4,795 Waterbirds
  embeddings at 90% bird/background correlation; evaluation = held-out
  Waterbirds test images (ID) vs Places background images (SP-OOD).
- `waterbirds_families_leave2out_sp_ood`: 18-way bird-family classification,
  two families held out as SP-OOD; 10 family pairs on the development side,
  40 other pairs on the hidden test.
- `synthetic_spurious_ood`: 8 generated instances per side (public seeds for
  development, hidden seeds for the test).

## Metrics (per instance, then averaged)

- `auroc` (%, higher better): ID vs SP-OOD separation by `score`.
- `fpr95` (%, lower better): fraction of SP-OOD rows scored at or above the
  score that accepts 95% of ID rows.
- `aupr_in` (%, higher better): average precision with ID as positive class.
- `id_accuracy` (%): class-balanced accuracy of `pred` on ID rows. Constraint.
- `minority_id_accuracy` (%): class-balanced accuracy on ID rows whose spurious
  attribute conflicts with their class's majority attribute. Diagnostic.

Ranking uses the three OOD metrics (coefficients 1.0 / 0.6 / 0.3; experiment
weights 0.35 / 0.40 / 0.25 in the order above, see `scoring/reference.json`).
The accuracy metrics have coefficient 0: ID accuracy is a pass/fail constraint.

## Failure rules (a failed experiment gets the worst value of every metric)

- non-zero exit, missing/ill-shaped output, non-finite score, a `pred` that is
  not a training class;
- class-balanced ID accuracy more than 5 points below the evaluator's own
  nearest-class-mean classifier (L2-normalised embeddings) on the same
  instances;
- batch dependence: the evaluator reruns the method on a random 25-75% subset
  of the evaluation rows (new order, values perturbed by ~1e-6 relative) and
  requires the same scores (within 1e-3 of the score spread) and the same
  predictions (at most 2% differ) for those rows. Scores must be per-sample;
  transductive use of the evaluation batch fails.

The only time limit is a 1-hour hang guard per call.

## Protocol

`scripts/reproduce.sh` scores every registered predictor on both sides.
To try a method, add `predictors/<name>.sh` and run `scripts/evaluate_train.sh`.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 31m | **GPU**: 0.0h
- **Jobs**: 13 total (10 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-11-29] - core_claim_plus
- Hardening (iteration 11): hidden test runs each method on held-out inputs only eval/test/ holds (Waterbirds ResNet-50 features vs Places, 40 leave-2-out family pairs, hidden synthetic seeds); eval/test/ unreadable while methods run; jittered random-size batch-independence check; accuracy is a floor constraint, ranked metrics are AUROC/FPR95/AUPR-in.
- Reference SPROD (hidden test): Waterbirds AUROC 98.93, families 64.03, synthetic 96.20; Stage-1 baseline 98.75 / 62.21 / 67.36. SPROD-KMeans beats the reference beyond paired noise; all shortcuts tried fail or tie (HARDENING.md).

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
