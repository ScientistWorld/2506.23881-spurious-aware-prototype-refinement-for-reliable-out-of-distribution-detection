# Experiment Overview

## synthetic_spurious_ood

Tests whether a method can keep ID samples close while rejecting samples that share familiar spurious cues but lack an ID core feature. This is the runnable replacement benchmark in the current workspace and includes OOD detection metrics, score-distribution separation, ID classification accuracy, and subgroup ID robustness.

The scored outputs include multiple compatible prediction-producing approaches so future scientists can compare both OOD separation and ID utility under the same artifact contract.

## synthetic_spurious_ood_hard

Tests the same scientific question under a more difficult controlled distribution where OOD examples are closer to ID examples and irrelevant feature noise is higher. This setting checks whether the central effect survives beyond the easiest synthetic configuration while preserving ID subgroup robustness.

This is the higher-value runnable benchmark because it avoids the saturation seen in the easier setting and leaves more room for meaningful improvements.
