# Evaluation

Evaluation reads prediction artifacts from `outputs/*/predictions.csv`. It does not import or execute code from `method/`.

Required columns are `split`, `label`, `pred`, and `score`. `split=id_test` is ID and `split=sp_ood` is OOD. Higher `score` must mean more ID-like.

Metrics:

- `auroc`: ROC AUC for separating ID from SP-OOD, reported as percent.
- `fpr95`: OOD false positive rate when 95% of ID samples are accepted, reported as percent.
- `aupr_in`: average precision with ID as the positive class, reported as percent.
- `id_accuracy`: classification accuracy on ID test samples, a constraint metric that prevents improving OOD detection by destroying ID utility.
- `worst_group_id_accuracy`: the lowest ID classification accuracy across label and spurious-group strata.
- `id_group_accuracy_gap`: the difference between best and worst ID stratum accuracy.
- `score_effect_size`: standardized separation between ID and SP-OOD score distributions.

## Protocol

Run `scripts/reproduce.sh` to regenerate the controlled datasets, baseline outputs, method outputs, and `scoring/scores.json`. Future methods can instead write compatible prediction CSVs under `outputs/` and call `scripts/evaluate.sh` directly.
