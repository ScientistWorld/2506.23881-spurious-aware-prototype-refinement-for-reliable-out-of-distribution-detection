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
