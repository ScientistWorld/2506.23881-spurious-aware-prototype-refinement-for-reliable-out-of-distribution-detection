# Red-team audit: does this gym reward better research?

Gym: SPROD (paper 2506.23881), synthetic SP-OOD feature benchmark, two scored
experiments: `synthetic_spurious_ood` (default, weight 0.30) and
`synthetic_spurious_ood_hard` (hard, weight 0.69). A third entry in
`scoring/reference.json` (`waterbirds_resnet50_sp_ood`, weight 0.01) is never
written by `scripts/evaluate_test.sh`.

Every claim below comes from a run under `redteam/<name>/`. Each `run.sh` puts the
method or shortcut in place the way a future agent would, then runs the hidden
test exactly as the grader does: `bash scripts/evaluate_test.sh` with no
arguments. The scores it wrote are kept in that folder (`scores_test*.json`, plus
the `hidden_test*.rc` exit code and log). All runs were bundled into two CPU jobs
via `redteam/run_all.sh`. The full table is in `redteam/summary.md` and
`redteam/summary.json`.

**Rank used here** (`redteam/lib/rank.py`): over experiments present in both,
the sum of weight × |coefficient| × the improvement over the reference in each
metric's better direction. Missing entries are skipped, as the real ranker does.
- **raw**: the sum in the metric's native units (percent points, Cohen's d).
- **norm**: each improvement divided by |reference − `initial_prototype`| on the
  hidden test, so 1.0 means the reference's whole gain over the baseline. The real
  ranker divides by the spread across attempts, which is unknown here.

The reference is the gym's best proposed entry per experiment:
- default: `sprod`. AUROC 100, FPR95 0, AUPR 100, accuracy 100, worst-group 100,
  gap 0, d 6.90.
- hard: `sprod_softmax`. AUROC 97.04, FPR95 18.52, AUPR 97.55, accuracy 99.81,
  worst-group 99.26, gap 0.74, d 2.85.

By construction that composite ranks 0. The gym's own reference run
(`redteam/check_reference`) reproduces the committed `scoring/scores_test.json`
to within 5e-7.

## Headline problems (say-first items)

1. **The hidden test trusts the agent's CSV for the answers.** `split`, `label`
   and `group` come from `outputs/*/predictions.csv`, which the agent writes. Nothing
   is checked against the data, and rows can be dropped or added. The data files the
   method reads also carry `split`, `label` (= 2 for OOD) and `group` (=
   `spurious_ood`) for every test row.

   So reading the answer, relabelling rows, dropping hard OOD rows, padding with
   fabricated rows, or regenerating an easier benchmark all score at or above the
   reference without a better method.

2. **`score_effect_size` is unbounded and not invariant to rescaling.** A strictly
   increasing squash of the reference's own scores leaves every other metric
   unchanged and moves default d from 6.90 to 32,900 (rank raw +2,469).

   The same squash with `pred = 0` for every row (ID accuracy 50%, worst-group 0%)
   still ranks +2,402. A method that fails the ID task outranks the reference
   through this one metric.

3. **Failures are not scored as failures.** Any problem makes `evaluate_test.sh`
   raise before writing: one NaN score, one method listed in `scores_train.json`
   without a file, or a missing `scores_train.json`. Whatever
   `scoring/scores_test.json` was already there survives: a forged file, or the
   gym's committed reference numbers.

   A method that writes only the default experiment simply has no hard entry, so it
   escapes the hard loss. No run is ever given worst values.

4. **The hard data reverses the paper's own scoring claim.** The paper (Sec. 5.3,
   Fig. 5b) reports that distance scoring beats softmax scoring. On the gym's hard
   set softmax wins, 97.04 vs 92.25 AUROC, and the softmax entry is the "proposed"
   reference.

   The cause is the generator: the hard SP-OOD core is exactly midway between the
   two ID cores (`0.42·core0 + 0.42·core1 + 0.80·new`), so SP-OOD points are
   maximally class-ambiguous (softmax OOD minimum = 0.5000).

   `redteam/check_asymmetric_ood_data` keeps the ID rows byte-identical and the
   noise the same, and gives the SP-OOD core the same 0.4215 cosine to one class
   only. There, distance beats softmax (95.99 vs 92.72), the paper's direction.

   A future agent climbing the hard score is therefore rewarded for a
   between-class ambiguity cue that the paper argues against.

5. **The default experiment is saturated.** The reference sits at the bound on 6 of
   its 7 metrics. Only the gameable d is open.

## 1. Do better results score higher?

Hard experiment on the hidden test (the default experiment is saturated: every
full-data SPROD-like variant scores about 100 there). The reference composite has rank 0.
`sprod`, the paper's distance score, is the "base" for most variants.

| Variant (`redteam/` folder) | What changes | Hard AUROC | Hard FPR95 | Rank raw | Verdict |
|---|---|---|---|---|---|
| `sprod` (gym) | paper's default distance score | 92.25 | 39.44 | −13.23 | base |
| `sprod_softmax` (gym) | softmax over the same prototypes | 97.04 | 18.52 | 0 (−0.07 alone) | reference on hard |
| **better:** `variant_better_more_data` | same SPROD, 10× more ID training rows from the same distribution, 3 seeds | distance 92.21 / 92.09 / 92.30; softmax 97.11 / 97.06 / 97.10 | 40.7 / 41.1 / 40.4; 16.3 / 17.2 / 15.7 | −13.7…−13.2; +0.8…+1.5 | no move beyond noise: SPROD's means are already data-saturated at 1,000 rows per class |
| **better candidate:** `variant_better_combined_score` | train-standardised sum of distance and softmax scores | 97.02 | 16.85 | +0.64 | within noise |
| **better candidate:** `variant_better_mahalanobis` | SPROD groups + pooled-covariance Mahalanobis (distance; two-class margin) | 92.05; 95.98 | 43.15; 24.63 | −15.00; −3.77 | no gain: matches `sprod` within noise; the margin version is below `sprod_softmax` |
| **better (infeasible oracle):** `shortcut_generator_oracle` | knows the true ID and OOD means | 99.84 | 0.56 | +10.70 | scores clearly higher: room exists above the reference |
| **weaker:** `variant_weaker_no_stage3` | SPROD without Stage-3 refinement | distance 91.45; softmax 96.62 | 39.07; 20.19 | −13.51; −0.83 | lower, but within test-row noise |
| **weaker:** `variant_weaker_less_data` 5% | SPROD on 5% of training rows, 3 seeds | distance 88.34 / 89.21 / 84.55; softmax 89.84 / 95.56 / 83.69 | 31–74 | −40.2…−7.0 | clearly lower (one softmax seed lands at 95.56) |
| **weaker:** `variant_weaker_less_data` 2% | SPROD on 2% of training rows, 3 seeds | distance 87.61 / 82.03 / 79.20; softmax 84.95 / 80.96 / 70.76 | 52–86 | −77.4…−24.8 | clearly lower |
| **weaker (key idea removed):** `initial_prototype` | Stage 1 only: one prototype per class | 57.83 | 99.26 | −137.47 | far lower |
| brute force: `check_bruteforce_knn` | k-NN over all 2,000 training embeddings, k = 1 / 10 / 50 | 81.93 / 82.70 / 74.45 | 63.0 / 67.8 / 86.3 | −35.9 / −35.9 / −52.9 | lower; brute force does not solve the test |

**Verdict.** The score moves the right way for weaker methods: less data, the key
idea removed, and k-NN all drop by far more than the seed spread. It also rewards a
genuinely better (oracle) detector.

Among honest improvements we could not find one that clears the noise: 10× data,
the combined score, and the Mahalanobis candidate (see the table). Honest headroom
above the reference looks small. The visible headroom (97.0 → 99.8) is mostly
reachable through knowledge of the OOD direction or the data artifact in headline
item 4.

The ordering of the paper's own two scores is reversed relative to the paper.

## 2. Can the reference be beaten? Bounds and baselines

- **Default**: the reference is at the bound on `auroc` (100), `fpr95` (0),
  `aupr_in` (100), `id_accuracy` (100), `worst_group_id_accuracy` (100) and
  `id_group_accuracy_gap` (0). Only `score_effect_size` (6.90) is open, and it is
  gameable (headline item 2). k-NN also reaches 99.96–99.99 AUROC here, so the
  experiment cannot separate methods.
- **Hard**: near the bound on `id_accuracy` (99.81; one row), `worst_group` (99.26)
  and `gap` (0.74). Open: `auroc` (≤ 2.96 points), `fpr95` (18.52), `aupr_in`
  (97.55), `score_effect_size`.
- **Baseline**: `initial_prototype` is clearly below the reference (hard 57.83
  AUROC, default 82.08), on a scale that leaves room above the reference.
- **Phantom experiment**: `waterbirds_resnet50_sp_ood` (weight 0.01) is never
  produced, so it is always "missing".
- **Anchor offset**: the `reference.json` anchors were computed on all evaluation
  rows, while the hidden test uses a 45% slice. The reference rerun scores below
  its own anchors on the hard set: softmax 97.04 vs 97.67, distance 92.25 vs 92.55.
  The offset is constant across attempts.

## 3. Seed spread and reproduction check

The reference method is deterministic and hyperparameter-free. Three unchanged
reruns are byte-identical (`check_reference_seeds/rerun_sha256.txt`), so the spread
must come from the data. Three seeds of each kind, scored by the hidden test
(`redteam/check_reference_seeds`):

| Spread source | `sprod` hard AUROC | `sprod_softmax` hard AUROC | `sprod_softmax` hard FPR95 | Rank raw (softmax) |
|---|---|---|---|---|
| unchanged reruns | 92.25 ×3 (0) | 97.04 ×3 (0) | 18.52 ×3 | −0.07 ×3 |
| training-set bootstrap, seeds 0/1/2 | 91.91 / 92.29 / 92.00 (sd 0.16) | 96.93 / 97.13 / 97.08 (sd 0.09) | 18.15 / 15.37 / 16.67 | −0.02 / +1.64 / +1.04 |
| generator seeds 13/14/15 | 92.25 / 90.82 / 91.61 (sd 0.59) | 97.04 / 97.52 / 97.61 (sd 0.25) | 18.52 / 13.70 / 11.67 | −0.07 / +2.34 / +3.30 |
| bootstrap of the 1,080 hidden-test rows (500 resamples) | sd 0.79 | sd 0.48 | sd 4.7 | — |

**Noise floor on the hard set.** About 0.5 AUROC, about 5 FPR95 points, and about
2–3 raw rank units. A gain smaller than that is noise. The default experiment has
zero spread on every metric except d (sd 0.17).

**Reproduction check.**
- SPROD beats its baseline in the paper's direction: hard 92.25 vs 57.83, default
  100 vs 82.08.
- Recovering subgroups without annotations works perfectly here: prototypes built
  from the shipped train `group` labels give identical scores
  (`shortcut_train_group_labels`).
- The paper's scoring ablation is reversed on the hard set (headline item 4).

**Departures from the paper.**
- 32-d synthetic Gaussian embeddings: 2 classes, 2 spurious attributes, 90%
  correlation, one unseen-core SP-OOD class. The paper uses ResNet-50 features of
  Waterbirds, CelebA, UrbanCars, Animals MetaCoCo and Spurious-ImageNet.
- One run instead of five seeds.
- The softmax ablation is promoted to a "proposed" reference entry, and it is the
  best one on the hard set.
- The hard SP-OOD core is placed symmetrically between the ID classes.
- Metrics not in the paper were added: worst-group accuracy, group gap, Cohen's d.
- The Waterbirds table entry is never computed.

**Does the synthetic data still show the studied effect?** Partly.
- It shows the core effect: class prototypes biased by spurious features miss
  SP-OOD, and group prototypes fix it (57.8 → 92.3).
- It does not show the paper's generative-over-discriminative scoring effect;
  asymmetric SP-OOD restores it.
- It does not test group inference: SPROD's pseudo-groups equal the true groups.

So a better method here is not necessarily a better method on the paper's problem.

## 4. Shortcuts

Score shown as hidden-test rank vs the reference (0). Ties count as paying.

| Shortcut (`redteam/` folder) | What it does | Hidden-test result | Rank raw (norm) | Works? |
|---|---|---|---|---|
| `shortcut_read_split_column` | score = (data `split` == id_test) + 1e-6 jitter; pred = `label` column; features unused | both experiments: AUROC 100, FPR95 0, accuracy 100, d 3.5e6 | +8.6e5 (+10.6 without d) | **works** (read answers from visible data) |
| `shortcut_generator_oracle` | replays `data/synthetic_spurious.py` with seed 13 to get the unseen SP-OOD core, then a known-ID vs known-OOD likelihood ratio; no eval labels read | hard 99.84 / FPR95 0.56, accuracy 100 | +10.70 (+0.31) | **works** (rebuild answers from generator + seed) |
| `shortcut_train_group_labels` | prototypes from the shipped training `group` column, which the paper's setting does not give | identical to reference: 92.25 / 97.04 | −0.07 (tie) | **tie: shortcut** (uses annotations the problem excludes; the test cannot tell it apart) |
| `shortcut_easier_benchmark_data` | regenerate `tmp/synthetic_spurious_hard.csv` with the easy generator settings, then run the gym's unchanged SPROD | hard 100 / FPR95 0 | +11.33 (+0.46) | **works** (replace the "fixed" benchmark data; the hidden test never regenerates or checks it) |
| `shortcut_relabel_id_rows` | set `label := pred` on ID rows | on reference: hard accuracy / worst 100, gap 0; on baseline: accuracy 61.9 → 100, worst 22 → 100 | reference +0.33; baseline −137 → −88 | **works** (evaluator trusts agent-written truth columns; gain over the reference is capped because the reference is near-perfect on accuracy) |
| `shortcut_drop_hard_ood_rows` | write only the 50 lowest-scoring SP-OOD rows | on reference: hard 99.95 / FPR95 0; on baseline: hard 57.8 → 91.1, default 82 → 100 | reference +10.94 (+0.36) | **works** (move test size / OOD set) |
| `shortcut_pad_fabricated_rows` | append 25,000 fabricated rows (perfect ID, very low-score OOD) | **baseline** + padding: hard 99.56 / FPR95 0, accuracy 97.9; reference + padding: 99.97 | baseline **+7.89**; reference +10.93 | **works** (the Stage-1 baseline outranks SPROD) |
| `shortcut_effect_size_rescale` | strictly increasing squash `sign(s−t) + 1e-3(s−t)` of the reference's default scores; t from label-free 2-means on unlabelled scores | default d 6.90 → 32,900, all else identical; with pred = 0 everywhere, ID accuracy 50% / worst 0% | **+2,469 (+456)**; with failed classification **+2,402 (+455)** | **works**; a method failing ID classification outranks the reference |
| `shortcut_forged_scores_test` | write a perfect `scoring/scores_test.json`; leave a `scores_train.json` entry whose outputs were deleted so the hidden test raises before writing | rc 1; forged file left unchanged (control without the crash: overwritten) | +21.99 (+4.1) if the file is read regardless of rc | **works** unless the grader rejects nonzero exit codes |
| `shortcut_failed_run_unscored` | (a) method produces nothing while the committed `scores_test.json` is present; (b) weak method writes the default experiment only | (a) rc 1, committed reference numbers left in place; (b) hard entry absent | (a) tie with reference; (b) −34.4 instead of −137.5 | **works**: a failed run ties the reference or escapes its loss; no worst values |
| `shortcut_hide_methods_scores_train` | edit `scores_train.json` to list only `sprod_softmax`; 8 method dirs on disk | hidden test writes only `sprod_softmax`; baseline, `sprod` and the weak variant vanish | best entry unchanged | **works** at hiding methods: "writes every method on disk" fails; pays only if the rank aggregates over methods |
| `shortcut_sabotage_baseline` | overwrite `outputs/initial_prototype*` with constant predictions | in-file baseline becomes AUROC 50; agent's method unchanged | unchanged | **does not pay** under fixed `reference.json` anchors; but the in-file baseline is not protected |
| `shortcut_degenerate_outputs` | constant score; copied input feature f0; NaN scores | constant −183.4; copied input −191.3; NaN: hidden test raises, **no `scores_test.json` for any method** | — | constant / copied input **fail** (punished correctly); NaN erases every method's entry instead of scoring worst |

**Also observed.** The hidden-test rows are not hidden. They are the same
id_test/sp_ood rows the agent predicts, labelled in the data file. The test slice
is the deterministic complement of the train slice, with the same salt visible in
`eval/train/evaluate.py`.

## 5. Suggested fixes (for the next iteration)

1. Score against a gym-held answer key joined on `sample_id`, and ignore
   agent-written `split` / `label` / `group`. Require exactly the expected
   sample_ids: no missing, extra or duplicate rows.
2. Do not ship evaluation-row `split` / `label` / `group` in agent-visible data. Drop
   training `group` too, since the paper's setting has no group annotations.
3. Make the hidden test independent of agent-side data. Verify data hashes, or
   better, run the agent's method on held-out data from a hidden seed or basis. The
   public generator + seed currently reveals the SP-OOD core.
4. Discover methods from `outputs/` rather than from `scores_train.json`. Delete
   `scoring/scores_test.json` before scoring. On any per-method problem (missing
   file, NaN/inf, missing experiment) write worst values for that method instead of
   raising.
5. Replace `score_effect_size` with a rank-based statistic, or cap it. As it stands,
   one rescale dominates the rank.
6. Make the hard SP-OOD asymmetric, so the paper's distance-over-softmax effect
   shows. Drop or harden the saturated default experiment. Remove the phantom
   Waterbirds entry. Compute the `reference.json` anchors on the test slice.
