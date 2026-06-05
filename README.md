# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
# Overview

The paper proposes SPROD, a post-hoc OOD detector for settings where ID data contains spurious correlations. It refines class prototypes into subgroup prototypes using misclassification patterns in the training embeddings, then scores test samples by nearest-prototype distance. This workspace implements the SPROD algorithm and evaluates it on a controlled SP-OOD feature benchmark with AUROC, FPR@95, AUPR-IN, and ID accuracy.

---

# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
# Problem

Detect out-of-distribution inputs when in-distribution training data contains spurious correlations. The ID task is supervised classification: each training sample has an input embedding and a class label. The detector must assign higher ID scores to held-out ID samples than to SP-OOD samples, which share spurious attributes with ID data but do not contain an ID class core feature.

The reusable benchmark in this workspace uses a controlled feature-space dataset with class-core, spurious, and irrelevant components. It preserves the SP-OOD challenge while avoiding unavailable large image assets.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
# Method

SPROD is a post-hoc prototype refinement method. It first normalizes feature embeddings and computes one mean prototype per ID class. It then classifies the training samples by nearest initial prototype. For each true class, correctly classified samples form one group prototype and samples misclassified as each other class form additional group prototypes. Finally, samples within each true class are reassigned to their nearest class-specific group prototype, and the group prototypes are refit once.

At inference, the sample is normalized and compared to every refined group prototype. The predicted class is the label of the nearest prototype. The OOD score is the negative distance to the nearest refined prototype, so larger values indicate more ID-like samples.

This implementation follows the paper's three stages exactly at feature level. The first runnable benchmark uses synthetic embeddings generated from class-core, spurious, and irrelevant components because the Waterbirds/CUB/Places image assets are not present in the workspace.

---

# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation

Evaluation reads prediction artifacts from `outputs/*/predictions.csv`. It does not import or execute code from `method/`.

Required columns are `split`, `label`, `pred`, and `score`. `split=id_test` is ID and `split=sp_ood` is OOD. Higher `score` must mean more ID-like.

Metrics:

- `auroc`: ROC AUC for separating ID from SP-OOD, reported as percent.
- `fpr95`: OOD false positive rate when 95% of ID samples are accepted, reported as percent.
- `aupr_in`: average precision with ID as the positive class, reported as percent.
- `id_accuracy`: classification accuracy on ID test samples, a constraint metric that prevents improving OOD detection by destroying ID utility.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
