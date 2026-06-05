# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation

Evaluation reads prediction artifacts from `outputs/*/predictions.csv`. It does not import or execute code from `method/`.

Required columns are `split`, `label`, `pred`, and `score`. `split=id_test` is ID and `split=sp_ood` is OOD. Higher `score` must mean more ID-like.

Metrics:

- `auroc`: ROC AUC for separating ID from SP-OOD, reported as percent.
- `fpr95`: OOD false positive rate when 95% of ID samples are accepted, reported as percent.
- `aupr_in`: average precision with ID as the positive class, reported as percent.
- `id_accuracy`: classification accuracy on ID test samples, a constraint metric that prevents improving OOD detection by destroying ID utility.
