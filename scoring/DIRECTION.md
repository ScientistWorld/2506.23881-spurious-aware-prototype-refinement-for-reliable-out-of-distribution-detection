# Research Direction

## Research Problem

The paper studies reliable out-of-distribution detection when in-distribution training data contains strong spurious correlations. The target setting is difficult because OOD samples may share familiar spurious cues with ID samples, so detecting them requires preserving class-relevant structure rather than relying on background or shortcut features.

## Core Contribution

Future improvements should stay in post-hoc feature-space OOD detection under spurious correlations. The contribution area is how to refine or use class/subgroup structure in pretrained embeddings without supervised OOD labels.

## Approach Scope

In-bounds changes include improved prototype refinement, subgroup discovery, robust distances, confidence calibration, or alternate scoring rules that still operate on the provided embeddings and train labels.

## Out of Bounds

Out-of-bounds changes include training a supervised ID/OOD classifier on evaluation OOD labels, changing the benchmark distribution to make the baseline trivial, or switching to a resource-scaling solution that avoids the spurious-correlation OOD problem.
