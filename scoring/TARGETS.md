# Evaluation Targets

## Primary: synthetic_spurious_ood

Improve ID-versus-spurious-OOD separation on the controlled feature benchmark.

- **Metric**: `auroc` (higher is better)
- **Companion metric**: `fpr95` (lower is better)
- **Separation diagnostic**: `score_effect_size` (higher is better)
- **Included comparisons**: every compatible prediction artifact discovered under `outputs/`
- **Run**: `scripts/reproduce.sh`, then `scripts/evaluate.sh`

## Constraint: synthetic_spurious_ood

Maintain ID classification quality while improving OOD detection. A method that rejects OOD by destroying ID class structure does not satisfy the reliability claim.

- **Metric**: `id_accuracy` (higher is better)
- **Subgroup metrics**: `worst_group_id_accuracy` (higher is better), `id_group_accuracy_gap` (lower is better)
- **Run**: `scripts/evaluate.sh`

## Primary: synthetic_spurious_ood_hard

Improve ID-versus-spurious-OOD separation when the OOD core is closer to ID cores and irrelevant noise is higher.

- **Metric**: `auroc` (higher is better)
- **Companion metric**: `fpr95` (lower is better)
- **Separation diagnostic**: `score_effect_size` (higher is better)
- **Included comparisons**: every compatible prediction artifact discovered under `outputs/`
- **Run**: `scripts/reproduce.sh`, then `scripts/evaluate.sh`

## Constraint: synthetic_spurious_ood_hard

Maintain ID classification quality on the harder setting.

- **Metric**: `id_accuracy` (higher is better)
- **Subgroup metrics**: `worst_group_id_accuracy` (higher is better), `id_group_accuracy_gap` (lower is better)
- **Run**: `scripts/evaluate.sh`
