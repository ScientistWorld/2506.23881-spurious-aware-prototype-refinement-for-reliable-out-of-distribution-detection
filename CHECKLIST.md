# Reproduction Checklist

## Briefing

- [x] `briefing/problem.md` method-agnostic
- [x] `briefing/evaluation.md` method-agnostic
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring

- [x] `scoring/reference.json`
- [x] `scoring/scores.json`
- [x] `scoring/EXPERIMENTS.md`
- [x] `scoring/TARGETS.md`
- [x] `scoring/CONSTRAINTS.md`
- [x] `scoring/DIRECTION.md`
- [x] Packaged job validated via `python validate.py --compare`

## Code

- [x] Method implementation in `method/`
- [x] Baseline implementation in `baseline/`
- [x] Independent evaluation code in `eval/`
- [x] Data generation/loading code in `data/`

## Scripts

- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh`
- [x] `scripts/baseline.sh`
- [x] `scripts/method.sh`
- [x] `scripts/run.sh`

## Environment

- [x] `environment/container.def`
- [x] `environment/setup.sh`

## Milestones

- [x] `method_runs`
- [x] `core_claim`
- [ ] `core_claim_plus`
- [ ] `secondary_claims`
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`
