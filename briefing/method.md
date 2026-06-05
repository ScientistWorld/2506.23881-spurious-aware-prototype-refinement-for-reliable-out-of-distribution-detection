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
