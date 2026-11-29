# Scientist Constraints

## Data

Use only what a predictor is given: training embeddings, training class labels
and the evaluation embeddings. Do not use OOD examples, group/attribute labels,
evaluation labels, or any file of the hidden test; do not modify
`data/waterbirds/features_public.npz` (the hidden test refuses a modified copy)
or the synthetic generator.

## Evaluation

Methods are scored only through `predictors/<name>.sh` (contract in
`briefing/evaluation.md`); `eval/` must not import from `method/`. Larger
`score` = more in-distribution. `pred` must be a training class.

## Method Scope

Post-hoc detectors on the given frozen embeddings: any way of summarising,
modelling or comparing the training embeddings and labels, any scoring rule.
Not allowed: transductive use of the evaluation batch (scores must be
per-sample), recovering answers from public raw images or other copies of the
test data, or training a binary ID/OOD classifier on OOD data.

## Compliance Checklist

- [ ] The method reads only its `--train` / `--eval` inputs and its own code
- [ ] Scores and predictions are per-sample (unchanged when other rows change)
- [ ] ID accuracy stays within 5 points of nearest-class-mean
- [ ] Runs through `scripts/evaluate_train.sh` without failures
