# Experiment Overview

All three experiments ask the same question: given frozen embeddings and class
labels of ID training data that contains a spurious correlation, can a detector
score held-out ID samples above spurious-OOD samples (which share the spurious
attributes but not the class content) while still classifying ID samples? Each
is scored on per-row outputs of the method; the hidden test uses instances that
are not in the development workspace.

## waterbirds_resnet50_sp_ood (weight 0.35)

The paper's main benchmark setting on real image features: birds on land/water
backgrounds at 90% correlation, SP-OOD = the same kinds of backgrounds without
a bird. Establishes whether a detector rejects "background only" inputs that a
background-reliant model would accept, on real pretrained features. Strong
detectors are close to the AUROC bound here; FPR at 95% ID acceptance and
AUPR-in still separate methods (the hidden set has ~300 SP-OOD images, so FPR
moves in steps of ~0.33 points).

## waterbirds_families_leave2out_sp_ood (weight 0.40)

The paper's realistic multi-class protocol (class-level leave-2-out): 18 bird
families are ID, two held-out families on the same backgrounds are SP-OOD,
averaged over many held-out pairs (40 on the hidden test). Establishes whether
a detector recognises an unseen object class that resembles known classes and
appears in familiar contexts. This is the hardest setting and has the most room
above current methods.

## synthetic_spurious_ood (weight 0.25)

A controlled feature model (class core + spurious attribute + irrelevant noise,
two classes x two attributes, SP-OOD = unseen cores partially similar to one ID
class on familiar attributes), averaged over 8 generated instances. Establishes
the spurious-OOD effect in isolation, on data whose structure is fully
controlled. Current methods are near the best this model allows from ID data
alone, so it mainly guards against regressions.

## Metrics (every experiment)

Ranked: `auroc` (coefficient 1.0), `fpr95` (0.6), `aupr_in` (0.3).
Constraint / diagnostic (coefficient 0): `id_accuracy` (must stay within 5
points of a nearest-class-mean classifier, else the experiment fails),
`minority_id_accuracy`.
