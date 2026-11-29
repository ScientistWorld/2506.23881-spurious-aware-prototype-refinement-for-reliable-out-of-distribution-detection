# Evaluation Targets

Every target is computed by `scripts/evaluate_test.sh` (hidden test) and
`scripts/evaluate_train.sh` (development) from the method's per-row outputs;
values below are the reference method (SPROD) on the hidden test, with the
Stage-1 class-prototype baseline in brackets.

## Primary: waterbirds_resnet50_sp_ood

Separate held-out Waterbirds images (ID) from bird-free Places backgrounds.
- `auroc` (higher is better): 98.93 [98.75]
- `fpr95` (lower is better): 5.33 [6.00]
- `aupr_in` (higher is better): 99.91 [99.89]

## Primary: waterbirds_families_leave2out_sp_ood

Separate ID bird families from two held-out families, mean over 40 pairs.
- `auroc` (higher is better): 64.03 [62.21]
- `fpr95` (lower is better): 91.87 [92.44]
- `aupr_in` (higher is better): 93.38 [93.09]

## Primary: synthetic_spurious_ood

Separate ID samples from unseen-core SP-OOD samples, mean over 8 instances.
- `auroc`: 96.20 [67.36]; `fpr95`: 21.27 [86.97]; `aupr_in`: 98.15 [84.64]

## Constraint: every experiment

Keep ID classification: class-balanced `id_accuracy` may not fall more than 5
points below the evaluator's nearest-class-mean classifier on the same
instances (floors on the hidden test: Waterbirds 71.67, families 54.34,
synthetic 61.69). Below the floor the experiment is scored as failed (worst
value of every metric). `minority_id_accuracy` is reported, not ranked.

## Constraint: per-sample scoring

A row's score and class may not depend on the other evaluation rows (checked by
rerunning on a random perturbed subset); a dependent method fails.
