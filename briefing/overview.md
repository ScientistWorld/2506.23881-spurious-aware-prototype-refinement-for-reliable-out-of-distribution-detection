# Overview

**Paper ID:** 2506.23881

**Title:** Spurious-Aware Prototype Refinement for Reliable Out-of-Distribution Detection

**Domain:** Computer vision / out-of-distribution detection

The paper proposes SPROD, a post-hoc OOD detector for settings where ID data contains spurious correlations. It refines class prototypes into subgroup prototypes using misclassification patterns in the training embeddings, then scores test samples by nearest-prototype distance. This workspace implements the SPROD algorithm and evaluates it on a controlled SP-OOD feature benchmark with AUROC, FPR@95, AUPR-IN, and ID accuracy.

The validated reproduction reaches `core_claim_plus` on two controlled feature-space settings. The default setting shows SPROD improving AUROC from 80.52 to 100.00 over the initial-prototype baseline; the harder setting improves AUROC from 56.85 to 92.55 while preserving ID accuracy.
