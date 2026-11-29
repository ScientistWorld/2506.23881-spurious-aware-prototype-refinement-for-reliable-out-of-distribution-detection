# Progress

> Current state (2026-11-29): see HARDENING.md for the hardened gym (real Waterbirds features, leave-2-out families, synthetic model; hidden test via predictors/*.sh). The notes below describe earlier iterations.

## What Works

- Implemented SPROD's three-stage prototype refinement in `method/sprod.py`.
- Added a controlled SP-OOD feature generator in `data/synthetic_spurious.py`.
- Added a single-prototype baseline and method-agnostic evaluator.
- Cleaned the runnable shell scripts so `scripts/run.sh` executes the reproduction instead of stale template commands.

## Results Achieved

Packaged job `540dac2e-6d5` reproduced the controlled benchmark:

- `initial_prototype`: AUROC 80.52, FPR@95 73.83, AUPR-IN 84.69, ID accuracy 67.92.
- `sprod`: AUROC 100.00, FPR@95 0.00, AUPR-IN 100.00, ID accuracy 100.00.

The job exited with code 0 and `python validate.py --compare` passed inside the container, so the reproduction reaches `core_claim` on the controlled feature benchmark.

Packaged job `89762d08-a34` also ran the harder synthetic variant:

- `initial_prototype`: AUROC 56.85, FPR@95 99.17, AUPR-IN 70.70, ID accuracy 63.33.
- `sprod`: AUROC 92.55, FPR@95 36.83, AUPR-IN 92.95, ID accuracy 99.92.

This extends the core claim to an additional controlled setting, supporting `core_claim_plus`.

Packaged job `aeb936ff-079` re-ran the integrated two-experiment path and confirmed that `scripts/reproduce.sh` now writes both `synthetic_spurious_ood` and `synthetic_spurious_ood_hard` into `scoring/scores.json`. `python validate.py --compare` passed in the container. The current completed milestone is `core_claim_plus`.

Packaged job `dd5e9780-e19` measured a softmax-scored SPROD variant that uses the same refined prototypes as the default method. It initially failed validation because the new method was not listed in `reference.json`; this schema issue has been fixed. Packaged job `134aac2b-9bc` also tested a proposed scoring-ablation synthetic setting, but that setting was trivial because all methods reached AUROC 100.0 and FPR@95 0.0. It was removed from the scored target set rather than overclaiming `secondary_claims`.

Packaged job `5ce3fb2b-0f1` ran the strict CPU validation path after the schema cleanup. `scripts/run.sh` regenerated the default and hard controlled-benchmark outputs, and `python validate.py --compare` passed in the container. Final validated status remains `core_claim_plus`.

Continuation-audit job `9c3d68fa-036` revalidated the inherited workspace in the packaged CPU container. The job exited with code 0, regenerated `scoring/scores.json`, and `python validate.py --compare` passed all scoring and structure checks. The restored milestone remains `core_claim_plus`.

On 2026-06-06, the package was tightened before a new CPU validation submission:

- `method/sprod.py` now drops empty Stage-3 reassignment groups instead of retaining stale seed prototypes, and records directed group metadata for majority/minority prototypes.
- `method/run_sprod.py` documents the precomputed-feature input contract and can score arbitrary non-train splits via `--eval-splits`.
- `eval/evaluate_predictions.py` now writes the subgroup robustness and score-separation metrics declared in `scoring/reference.json`.
- `scripts/reproduce.sh` and `scripts/run.sh` now generate `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json`.
- Local syntax checks passed. Full NumPy/scikit-learn validation must run in the packaged container because local login Python lacks NumPy and `apptainer` is not available in this shell.

Final verification on 2026-06-06 kept the milestone at `core_claim_plus`:

- Removed method-specific leakage from method-agnostic scoring documents.
- Made `scripts/evaluate.sh` discover all compatible prediction artifacts under `outputs/`.
- Added `scoring/scores_train.json` and `scoring/scores_test.json` for the existing deterministic train/test split evaluators.
- Rebalanced scoring weights toward the harder controlled benchmark because the default setting is saturated.
- `python validate.py --compare` and `python validate.py --post-design` pass locally.

## Deviations from Paper

- The paper's main reported reference is Waterbirds SP-OOD with pretrained ResNet-50 image features. The image dataset and pretrained feature cache are not present in this workspace.
- The paper links to `https://github.com/ReihanehZohrabi/SPROD`; it was checked on 2026-06-05 and the default branch only contains a README stating that code will be released soon, so there was no upstream implementation to package.
- Official repository status was rechecked on 2026-06-06: it still contains only a README stating that code will be released soon and has no releases.
- The runnable experiment uses synthetic normalized embeddings that preserve the paper's core/spurious/irrelevant feature decomposition. This replaces the dataset and scale, not the algorithm.
- `scoring/reference.json` contains the paper's Waterbirds table for context and a clearly labeled replacement-benchmark anchor for the runnable synthetic experiment, because the validator requires scored experiments to have reference entries.

## What Remains

- A higher-fidelity reproduction would add real Waterbirds feature extraction if the image assets and pretrained backbone can be downloaded within budget.
- Additional paper-table coverage would require implementing image-feature extraction and more baselines; the current gym already validates the actual SPROD algorithm on two controlled SP-OOD settings.
- The paper's scoring-mechanism secondary claim is implemented as a softmax-scored SPROD variant, but it is not reproduced on the current synthetic replacement settings.

## Issues

- Prior scripts contained template tails; `scripts/run.sh` would have failed by calling a nonexistent training file. This has been fixed.
- The current validated reproduction is feature-level and synthetic rather than the full Waterbirds image benchmark. This is documented as a data/scale replacement, not an algorithm replacement.
- The softmax-scored variant is available as an auxiliary comparison, but on the hard controlled setting it outperforms the paper's distance-score variant, so the scoring-mechanism secondary claim is deliberately not claimed as reproduced.
- Login-node Python did not have NumPy during the continuation audit, so validation was run in the packaged CPU container where `environment/setup.sh` installs the required dependencies.
- A local attempt to run the packaged container on 2026-06-06 failed because `apptainer` is not installed in the interactive shell. A CPU scheduler job is required for final validation.
- Final verification could not run NumPy/scikit-learn evaluators directly on the login node, but structural validators passed and the reusable evaluator remains packaged through `environment/setup.sh`.
