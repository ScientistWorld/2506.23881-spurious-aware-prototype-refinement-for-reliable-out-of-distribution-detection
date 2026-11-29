# Research Direction

## Research Problem

Reliable OOD detection when the ID training data has spurious correlations:
OOD inputs that share familiar spurious cues (backgrounds, contexts) with ID
data must be rejected, which requires modelling the class-relevant structure of
pretrained embeddings rather than the shortcut.

## Core Contribution

Better post-hoc modelling of class (and latent sub-group) structure in frozen
embeddings, without group labels, OOD data or tuning data, so that the
resulting per-sample score separates ID from spurious OOD.

## Approach Scope

In bounds: richer class-conditional / group-conditional models, better ways to
discover under-represented groups, distance or likelihood scores, feature
transforms learned from ID training data, combinations of scoring rules. The
multi-class leave-2-out families setting has the most headroom; the Waterbirds
setting leaves room in FPR95; the synthetic model is near its ceiling.

## Out of Bounds

Using evaluation labels, OOD examples or the hidden test's files; transductive
scoring over the evaluation batch; recovering test membership from public raw
images; gaining rank only through ID classification (accuracy is a constraint,
not a ranked target).
