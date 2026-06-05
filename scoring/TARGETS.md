# Evaluation Targets

## Primary: synthetic_spurious_ood

Improve ID-versus-spurious-OOD separation on the controlled feature benchmark.

- **Metric**: `auroc` (higher is better)
- **Companion metric**: `fpr95` (lower is better)
- **Run**: `scripts/reproduce.sh`, then `scripts/evaluate.sh`

## Constraint: synthetic_spurious_ood

Maintain ID classification quality while improving OOD detection. A method that rejects OOD by destroying ID class structure does not satisfy the reliability claim.

- **Metric**: `id_accuracy` (higher is better)
- **Run**: `scripts/evaluate.sh`
