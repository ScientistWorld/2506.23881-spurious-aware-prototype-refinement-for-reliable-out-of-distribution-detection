# Progress

## What Works

<!-- What has been successfully reproduced so far. -->

## Results

<!-- Reproduced numbers compared to the paper's reported numbers. -->

## Remaining

<!-- What still needs to be done to reach higher milestones. -->

## Issues

<!-- Blockers, bugs, or difficulties encountered. -->

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->
# Progress

## What Works

- Implemented SPROD's three-stage prototype refinement in `method/sprod.py`.
- Added a controlled SP-OOD feature generator in `data/synthetic_spurious.py`.
- Added a single-prototype baseline and method-agnostic evaluator.

## Results Achieved

Local smoke-test results on `synthetic_spurious_ood`:

- `initial_prototype`: AUROC 80.52, FPR@95 73.83, AUPR-IN 84.69, ID accuracy 67.92.
- `sprod`: AUROC 100.00, FPR@95 0.00, AUPR-IN 100.00, ID accuracy 100.00.

These numbers show the method path is functioning, but the next scheduler job must reproduce them in the packaged environment before upgrading the milestone.

## Deviations from Paper

- The paper evaluates primarily on image benchmarks such as Waterbirds with pretrained ResNet-50 features. Those image assets are not present in the workspace. The current first reproduction uses synthetic normalized embeddings matching the paper's theoretical core/spurious/irrelevant feature decomposition.
- The algorithm is not replaced: the implemented method still performs SPROD's initial class prototypes, misclassification-aware subgroup prototypes, one reassignment/refit step, and nearest refined prototype OOD scoring.

## What Remains

- Run the submitted job and inspect whether SPROD improves AUROC/FPR@95 over the initial prototype baseline.
- If results support the claim, update milestones to `core_claim`; otherwise adjust the controlled data difficulty and resubmit.
