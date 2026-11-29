# Evaluation

## Interface (how a method is scored)

A method is an executable script `predictors/<name>.sh`, called as

    bash predictors/<name>.sh --train TRAIN.npz --eval EVAL.npz --out OUT.npz

- `TRAIN.npz`: `x` (n, d) float32 embeddings, `y` (n,) int class labels.
- `EVAL.npz`: `x` (m, d) float32 embeddings, rows in random order (no labels).
- `OUT.npz` (written by the method): `score` (m,) finite floats, higher = more
  in-distribution, and `pred` (m,) integer class labels taken from `y`.

The working directory is the workspace root. Every `predictors/*.sh` is scored.
`scripts/evaluate_train.sh` scores them on public development instances
(`scoring/scores_train.json`); the hidden test (`scripts/evaluate_test.sh`,
`scoring/scores_test.json`) calls them the same way on held-out instances that
are not in the workspace you develop in. The evaluator keeps all answers in
memory; the method never sees ID/OOD labels, classes of evaluation rows, or
group labels.

## Experiments (each averaged over its instances)

- `waterbirds_resnet50_sp_ood`: one instance; training = 4,795 Waterbirds
  embeddings at 90% bird/background correlation; evaluation = held-out
  Waterbirds test images (ID) vs Places background images (SP-OOD).
- `waterbirds_families_leave2out_sp_ood`: 18-way bird-family classification,
  two families held out as SP-OOD; 10 family pairs on the development side,
  40 other pairs on the hidden test.
- `synthetic_spurious_ood`: 8 generated instances per side (public seeds for
  development, hidden seeds for the test).

## Metrics (per instance, then averaged)

- `auroc` (%, higher better): ID vs SP-OOD separation by `score`.
- `fpr95` (%, lower better): fraction of SP-OOD rows scored at or above the
  score that accepts 95% of ID rows.
- `aupr_in` (%, higher better): average precision with ID as positive class.
- `id_accuracy` (%): class-balanced accuracy of `pred` on ID rows. Constraint.
- `minority_id_accuracy` (%): class-balanced accuracy on ID rows whose spurious
  attribute conflicts with their class's majority attribute. Diagnostic.

Ranking uses the three OOD metrics (coefficients 1.0 / 0.6 / 0.3; experiment
weights 0.35 / 0.40 / 0.25 in the order above, see `scoring/reference.json`).
The accuracy metrics have coefficient 0: ID accuracy is a pass/fail constraint.

## Failure rules (a failed experiment gets the worst value of every metric)

- non-zero exit, missing/ill-shaped output, non-finite score, a `pred` that is
  not a training class;
- class-balanced ID accuracy more than 5 points below the evaluator's own
  nearest-class-mean classifier (L2-normalised embeddings) on the same
  instances;
- batch dependence: the evaluator reruns the method on a random 25-75% subset
  of the evaluation rows (new order, values perturbed by ~1e-6 relative) and
  requires the same scores (within 1e-3 of the score spread) and the same
  predictions (at most 2% differ) for those rows. Scores must be per-sample;
  transductive use of the evaluation batch fails.

The only time limit is a 1-hour hang guard per call.

## Protocol

`scripts/reproduce.sh` scores every registered predictor on both sides.
To try a method, add `predictors/<name>.sh` and run `scripts/evaluate_train.sh`.
