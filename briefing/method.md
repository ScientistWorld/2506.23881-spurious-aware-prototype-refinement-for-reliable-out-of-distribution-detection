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
