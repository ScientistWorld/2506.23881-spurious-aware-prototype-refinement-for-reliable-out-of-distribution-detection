# Verification Report

## Initial Assessment

The workspace contained a valid `core_claim_plus` reproduction of the paper's feature-space SP-OOD claim on two controlled settings. The method implementation, baseline, data generator, and active `scores.json` were present. The main issues were packaging and gym hygiene: split score files were missing despite train/test evaluators existing, several method-agnostic scoring documents mentioned implementation-specific names, and `scripts/evaluate.sh` enumerated only the inherited method directories.

## Issues Found

- **Minor**: `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` leaked method-specific terminology or fixed method names into documents intended for from-scratch scientist agents.
- **Minor**: `scoring/scores_train.json` and `scoring/scores_test.json` were absent while `eval/train/`, `eval/test/`, `scripts/evaluate_train.sh`, and `scripts/evaluate_test.sh` were present.
- **Minor**: `scripts/evaluate.sh` was tied to known output directory names instead of discovering compatible prediction artifacts.
- **Minor**: generated replacement-benchmark anchors in `scoring/reference.json` were described in text but did not carry explicit `notes` fields, and the runnable scoring weights under-emphasized the harder, less saturated setting.

## Fixes Applied

- Rewrote the method-agnostic scoring documents to describe problem targets, constraints, and experiments without exposing the paper's implementation details.
- Added `scoring/scores_train.json` and `scoring/scores_test.json` for the deterministic train/test split artifacts using the existing prediction CSVs.
- Updated `scripts/evaluate.sh` to discover `outputs/*/predictions.csv` and map `_hard` directories to the hard experiment.
- Added explicit generated-anchor notes to the synthetic experiments in `scoring/reference.json` and changed runnable weights to 0.30 for the default setting and 0.69 for the harder setting, keeping the paper Waterbirds context at 0.01.
- Removed transient Python cache directories.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can reuse the packaged method, outputs, and scores; from-scratch agents can read the method-agnostic problem/evaluation/scoring files without seeing the paper's implementation. The evaluator reads prediction artifacts, does not import from `method/`, and validates train/test split artifacts. Local `python validate.py --compare` and `python validate.py --post-design` both pass.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: controlled synthetic feature benchmark rather than the paper's full Waterbirds image benchmark
