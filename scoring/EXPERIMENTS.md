# Experiment Overview

## synthetic_spurious_ood

Tests whether a method can keep ID samples close while rejecting samples that share familiar spurious cues but lack an ID core feature. This is the runnable replacement benchmark in the current workspace and includes OOD detection metrics, score-distribution separation, ID classification accuracy, and subgroup ID robustness.

This experiment also reports a softmax-scored SPROD variant as an auxiliary comparison. It uses the same refined prototypes as SPROD and changes only the ID-confidence score.

## synthetic_spurious_ood_hard

Tests the same scientific question under a more difficult controlled distribution where OOD examples are closer to ID examples and irrelevant feature noise is higher. This setting checks whether the central effect survives beyond the easiest synthetic configuration while preserving ID subgroup robustness.

The softmax-scored SPROD variant is included for transparency. On this controlled replacement setting it performs better than distance scoring, so this gym does not claim to reproduce the paper's scoring-mechanism secondary result.
