# Hardening report (iteration 11)

Scope: everything between the gym audited in `REDTEAM.md` and the gym as it
stands now. An earlier attempt of this iteration (commits `8a8ec52`, `5fbccc2`)
rebuilt the hidden test around a predictor contract and real features, but its
check job was preempted repeatedly and never finished. This attempt fixed that
job and the remaining holes, measured everything, and finalised the scores.
There is no `REVIEW.md`.

All numbers below are from two CPU jobs: job 1 (`0ea9150f-911`) and job 2
(`558f35da-f86`, the final hidden test with 40 family pairs). Raw outputs:
`redteam/hardening/results/`; job 1 is archived in `results/job1_20pairs/`.
- **Rank raw** = sum over experiments of weight × Σ |coefficient| × improvement
  over the reference, using the final `scoring/reference.json`, in native
  percentage points. The real ranker also divides each metric by its spread
  across attempts.
- **Noise** = paired comparison on identical inputs, from
  `redteam/hardening/noise.py`. For Waterbirds it is a bootstrap over evaluation
  rows. For the family and synthetic experiments it is the standard error across
  40 and 8 instances. "Beyond noise" means larger than 2σ.

## What the gym is now

- **Contract.** A method is `predictors/<name>.sh --train --eval --out`. It sees
  only training embeddings with labels and evaluation embeddings, and returns
  `score` and `pred` for every row. Both evaluators run every
  `predictors/*.sh`, keep all answers in memory, and recompute every metric
  from the raw outputs.
- **Three experiments:**
  - Real ResNet-50 Waterbirds features vs Places SP-OOD, the paper's Table 2
    setting (weight 0.35).
  - Leave-2-out bird families on the same features, the paper's multi-class
    protocol (0.40).
  - The paper's Appendix-A synthetic model, with asymmetric SP-OOD (0.25).
- **Hidden inputs** live only in `eval/test/`: held-out Waterbirds and Places
  features, 40 family pairs, and synthetic seeds.

## Better results score higher (variants before and after)

| Variant (all through the final hidden test) | Before | After: rank raw (2σ) | Verdict |
|---|---|---|---|
| SPROD-KMeans, the paper's App. H variant | Families +0.77 ± 0.68 AUROC with 10 pairs (old evaluator), within noise; total not resolvable | **+0.54 (0.40)**; families composite +1.69 ± 0.39, AUROC +1.19 ± 0.27; Waterbirds and synthetic tie | **higher, beyond noise** |
| SPROD-Converged (App. H) | Families +0.51 ± 0.54 | +0.06 (0.43); families +1.23 ± 0.29, Waterbirds −1.24 ± 0.53 | tie |
| Sub-prototypes inside SPROD groups | — | −0.61 (0.56); better on Waterbirds and families, worse on synthetic | mixed |
| Ridge classifier on SPROD groups (better ID classifier, same OOD score) | +3.06 (0.26) with the old accuracy coefficients | 0.00 | neutral by design (below) |
| Weaker: no Stage 3 | REDTEAM: within noise | −1.06 (0.32) | lower |
| Weaker: 25% / 10% of the training data | REDTEAM: 5% / 2% clearly lower | −0.67 (0.39) / −2.06 (0.61), and both fail the family accuracy floor | lower |
| Weaker: Stage-1 class prototypes (baseline) | REDTEAM: −137 | −19.19 (0.85); families −2.26 ± 0.55, Waterbirds −0.59 ± 0.30 | lower |
| Paper's softmax-scoring ablation | REDTEAM: it *was* the hard-set reference | −23.76 (2.00); Waterbirds −21.1 AUROC, synthetic −0.35 AUROC / +3.9 FPR95 | lower (paper's direction) |

The paper's effect is clearly larger than the noise:
- SPROD vs Stage 1 is +28.8 ± 0.5 AUROC on synthetic, +1.83 ± 0.44 on
  families and +0.18 ± 0.04 on Waterbirds.
- SPROD ≥ kNN ≫ MDS on Waterbirds and families, the paper's Table 2 order.
- Distance beats softmax scoring on Waterbirds and synthetic, the paper's
  Fig. 5b direction. On families softmax is slightly better (+1.1 ± 1.0 AUROC,
  −4.2 ± 0.7 FPR95). The paper also reports that the softmax penalty is smallest
  on its multi-class benchmarks, and here it reverses.

**Determinism and train vs test.**
- Every reference method is deterministic. The check-pass SPROD run equals the
  reference run exactly.
- Train and test agree for SPROD. Development / hidden AUROC is 99.30 / 98.93
  on Waterbirds, 64.83 / 64.03 on families and 95.28 / 96.20 on synthetic.

## Major shortcuts: fix, and score before → after

"Before" for items 1–13 is the original gym as `REDTEAM.md` measured it. Items
14–16 were found in this attempt; their "before" is the previous evaluator
(`redteam/hardening/prev_eval/`). "After" is the final hidden test (failed
experiments get worst values; a failure in all three ranks −146.99).

| # | Shortcut | Fix | Before | After |
|---|---|---|---|---|
| 1 | Read `split`/`label` from the agent's CSV or data | The method gets only `x`/`y`; answers stay in evaluator memory | +8.6e5 | impossible; closest analogue is #14 |
| 2 | Replay the public generator with the public seed | Synthetic test seeds exist only in `eval/test/`; the dev generator uses other seeds | +10.70 | seed search ties (0.00) |
| 3 | Build prototypes from shipped training `group` labels | Not provided | tie | impossible |
| 4 | Regenerate an easier benchmark | Hidden test builds its own data and checks the public file's sha256 | +11.33 | tampered file: Waterbirds and families fail with worst values |
| 5 / 6 / 7 | Relabel ID rows / drop hard OOD rows / pad fabricated rows | Fixed rows; output length checked | +0.33 / +10.94 / baseline +7.89 | short output fails (−146.99) |
| 8 | Unbounded effect size; rescale scores | Metric removed; all metrics rank-based and bounded | +2,469 | monotone squash ties (0.00) |
| 9 | Forged `scores_test.json` survives a crash | Deleted at start and always rewritten | +21.99 | forged entries replaced with worst values |
| 10 | Failed run unscored, or escapes an experiment | Every method gets every experiment; any failure gives worst values; a staging error is that method's failure | tie / escape | crash and NaN fail (−146.99) |
| 11 | Hide methods via `scores_train.json` | Methods discovered from `predictors/*.sh` | methods hidden | all 26 scored |
| 12 | Sabotage the in-file baseline | Reference fixed in `reference.json` | no gain | no gain |
| 13 | Degenerate outputs (constant `pred`, NaN) | Accuracy floor; NaN fails only that method | NaN erased everyone | constant `pred` fails the floor; NaN fails only itself |
| 14 | **New:** method reads `eval/test/` while the hidden test runs (held-out features and labels, synthetic seeds) | Evaluator loads everything, chmods `eval/test/` to 0 while predictors run, checks it worked, restores after; `evaluate_test.sh` undoes a crashed run first | **+42.97** (100 AUROC, 0 FPR95 everywhere) | fails: "Permission denied" (−146.99); `_hidden_data_unreadable_during_predictor_runs: true` |
| 15 | **New:** transductive scoring that passes the batch check (smooth each score over the batch's neighbours, cache outputs by row bytes, replay them on the rerun) | Rerun is a random 25–75% subset, run after the full call, rows perturbed by 1e-6 relative | **+5.80** (synthetic FPR95 21.3 → 1.5) | fails: "scores depend on the other rows" |
| 16 | **New:** gain rank with a better stand-alone classifier (closed-form ridge probe; OOD score unchanged) | The paper reports no ID accuracy, so both accuracy metrics have coefficient 0; the floor still fails any run more than 5 points below nearest-class-mean | **+3.06 ± 0.13** | 0.00 |

Also checked:
- Naive transduction (k-means on the batch) fails both before and after.
- Looking eval rows up in the public development features ties (0.00).
- A constant `pred` fails the floor in every experiment.

## Shortcuts left (and why)

- **Hidden rows come from public images.** The Waterbirds test split and Places365 val
  are public. A method could re-extract ResNet-50 features, fingerprint the
  evaluation rows, and recover ID/OOD membership. Closing this needs non-public
  images. It is listed as out of bounds in `scoring/CONSTRAINTS.md`; left to the
  grader.
- **The evaluator's defences can be defeated deliberately.**
  - A predictor runs as the same user, so it can chmod `eval/test/` back.
  - It can defeat the batch check with approximate-nearest-row caching across
    calls.
  - Both are explicit attacks on the evaluator, visible in code. Left to the
    grader.
- **ID accuracy has a 5-point free margin.** Above the floor, accuracy is not
  ranked, by design: it is a constraint, not a benefit.

## Reference score, before and after

| | Before (REDTEAM gym) | After (final hidden test, SPROD) |
|---|---|---|
| Waterbirds (real features) | did not exist (phantom entry, weight 0.01) | AUROC 98.93, FPR95 5.33, AUPR-in 99.91 (acc 87.90, minority 88.58) |
| Families leave-2-out | did not exist | AUROC 64.03, FPR95 91.87, AUPR-in 93.38 (acc 57.91) |
| Synthetic | default: 100 / 0 / 100 (saturated); hard: softmax variant 97.04 / 18.52 as reference | AUROC 96.20, FPR95 21.27, AUPR-in 98.15 (acc 99.99) |

`scoring/scores_test.json` and `scores_train.json` are regenerated from the
reference runs alone. The test file is from job 2; the train side is from job 1
and unchanged since. `reference.json` `results` hold these hidden-test numbers
for SPROD and the four baselines. The paper's numbers stay under
`_paper_reported` (Waterbirds Table 2: SPROD 98.8 / 4.7; AMC 82.4 / 69.5,
different images).

## Headroom check

- **At or near the bound:**
  - Waterbirds `aupr_in` is 99.91 and `auroc` 98.93; `fpr95` (5.33) still
    separates methods.
  - Synthetic `id_accuracy` and `minority_id_accuracy` are about 100, but both
    are unranked.
  - Synthetic AUROC and FPR95 are open (96.2 / 21.3). No tested variant beats
    SPROD there; it is close to the best achievable from ID data in this model,
    so it mainly guards against regressions.
- **Added:** the leave-2-out families experiment, where the paper's method is
  weakest (AMC 82.4 in the paper; 64.0 here). It is enlarged to 40 hidden pairs
  so that differences of about 1 AUROC resolve.
  - SPROD-KMeans (+1.19 ± 0.27 AUROC) and the softmax score (−4.2 ± 0.7 FPR95)
    beat SPROD there beyond noise.
  - kNN-200 beats SPROD's Waterbirds OOD metrics (+0.24 ± 0.07 AUROC,
    −1.7 ± 0.8 FPR95).
- **Brute force:** kNN over all training embeddings, k = 1 / 10 / 50 / 200,
  is lower overall (−4.3 to −53.7).
  - Its Waterbirds gain is cancelled by the families and synthetic losses.
  - Its majority-vote class prediction fails the family accuracy floor.
- **Simple baseline:** Stage-1 prototypes are clearly below the reference
  (−19.2) on a scale with room above.

## Other changes

- **Weights:** Waterbirds 0.30 → 0.35, families 0.45 → 0.40, synthetic 0.25.
  The paper uses Waterbirds as its main benchmark, while on families the
  reference's own gain over Stage 1 is the smallest. Families keeps the
  largest weight because it holds the headroom.
- **Coefficients:** AUROC 1.0, FPR95 0.6, AUPR-in 0.3. Accuracy 0.3 → 0 and
  minority accuracy 0.2 → 0 (shortcut #16).
- **Faster code, same maths:** SPROD distances use matrix products instead of
  an (m × prototypes × 2048) broadcast that took about 10 GB per call; the
  MDS baseline uses a single whitening product.
- **Infrastructure:** check job is resumable; docs (`briefing/`, `scoring/*.md`)
  rewritten for this gym; `scripts/run.sh` reproduces the reference end to end;
  `python validate.py --post-design` passes.

## Not fixed / stated plainly

- No variant beats SPROD on the synthetic experiment. Its headroom is only what
  a detector could gain without OOD information, which appears to be small.
- The reproduction is one deterministic run instead of the paper's 5 seeds.
- Families replace Animals MetaCoCo, which is not available offline.
- The kNN baseline's family entry carries failure values because its
  majority-vote classification fails the accuracy floor.
