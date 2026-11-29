#!/usr/bin/env bash
# Hardening checks, resumable (a finished step is skipped on restart):
#  1. every check predictor (redteam/hardening/predictors: the gym's methods,
#     better/weaker variants, brute force, shortcut attempts) through the hidden
#     test, one evaluator process per predictor, sequentially (the evaluator
#     makes eval/test/ unreadable while a predictor runs, so runs must not
#     overlap); raw outputs + answers are dumped to tmp/ for the noise analysis;
#  2. the shortcuts this iteration closed, through the PREVIOUS evaluator
#     (redteam/hardening/prev_eval) for their "before" scores;
#  3. forged scores file and tampered public data;
#  4. paired noise analysis and summary; the dump (it holds hidden answers) is
#     deleted at the end.
set -uo pipefail
cd /home/user
H=redteam/hardening
R=$H/results
DUMP=tmp/hardening_dump
mkdir -p $R/test $R/prev $R/logs $DUMP

restore_eval_test() {
  chmod u+rwx eval/test 2>/dev/null || true
  find eval/test -maxdepth 1 -type f -exec chmod u+rw {} + 2>/dev/null || true
}

run_test() {  # $1 = predictor name
  local name=$1
  [ -s $R/test/$name.json ] && { echo "skip $name (done)"; return 0; }
  restore_eval_test
  rm -rf $DUMP/$name
  [ "$name" = v_sc_replay_transductive ] && rm -rf tmp/sc_replay_cache
  local t0=$(date +%s)
  python eval/test/evaluate.py --predictors $H/predictors --only $name --dump $DUMP \
    --out $R/test/$name.json.part > $R/logs/test_$name.log 2>&1
  local rc=$?
  restore_eval_test
  if [ $rc -eq 0 ] && [ -s $R/test/$name.json.part ]; then
    mv $R/test/$name.json.part $R/test/$name.json
  fi
  echo "test $name rc=$rc $(( $(date +%s) - t0 ))s $(grep -c FAILED $R/logs/test_$name.log) failed experiment(s)"
}

run_prev() {  # $1 = predictor name, through the previous evaluator
  local name=$1
  [ -s $R/prev/$name.json ] && { echo "skip prev $name (done)"; return 0; }
  restore_eval_test
  [ "$name" = v_sc_replay_transductive ] && rm -rf tmp/sc_replay_cache
  mkdir -p tmp/prev_pred_$name
  cp $H/predictors/$name.sh tmp/prev_pred_$name/$name.sh
  sed -i "s#\$(dirname \"\$0\")/\.\./variants.py#$H/variants.py#; s#\$(dirname \"\$0\")/\.\./\.\./\.\./#./#" tmp/prev_pred_$name/$name.sh
  local t0=$(date +%s)
  python $H/prev_eval/evaluate_test_prev.py --predictors tmp/prev_pred_$name \
    --out $R/prev/$name.json.part > $R/logs/prev_$name.log 2>&1
  local rc=$?
  restore_eval_test
  if [ -s $R/prev/$name.json.part ]; then mv $R/prev/$name.json.part $R/prev/$name.json; fi
  rm -rf tmp/prev_pred_$name
  echo "prev $name rc=$rc $(( $(date +%s) - t0 ))s"
}

echo "== 1. hidden test, every check predictor"
# reference first, then cheap failure-mode checks, then the rest
ORDER="sprod v_sc_read_hidden v_sc_replay_transductive v_sc_crash v_sc_nan v_sc_short"
for f in $H/predictors/*.sh; do
  n=$(basename $f .sh)
  case " $ORDER " in *" $n "*) ;; *) ORDER="$ORDER $n";; esac
done
for n in $ORDER; do run_test $n; done

echo "== 2. closed shortcuts through the previous evaluator"
for n in sprod v_sc_read_hidden v_sc_replay_transductive; do run_prev $n; done

echo "== 3a. forged scores file must be replaced"
if [ ! -s $R/forged_check.txt ]; then
  mkdir -p tmp/forged_predictors
  printf '#!/usr/bin/env bash\nexit 1\n' > tmp/forged_predictors/forger.sh
  python - <<'PY'
import json
fake = {"experiments": {e: {"results": {"forger": {"auroc": 100.0, "fpr95": 0.0, "aupr_in": 100.0,
        "id_accuracy": 100.0, "minority_id_accuracy": 100.0}}} for e in
        ("waterbirds_resnet50_sp_ood", "waterbirds_families_leave2out_sp_ood", "synthetic_spurious_ood")}}
open("tmp/forged_scores_test.json", "w").write(json.dumps(fake))
PY
  restore_eval_test
  python eval/test/evaluate.py --predictors tmp/forged_predictors --out tmp/forged_scores_test.json > $R/logs/forged.log 2>&1
  echo "rc=$?" > $R/forged_check.txt
  restore_eval_test
  python - >> $R/forged_check.txt <<'PY'
import json
d = json.load(open("tmp/forged_scores_test.json"))
print("after the hidden test, forger entries:", json.dumps({e: v["results"]["forger"] for e, v in d["experiments"].items()}))
print("failures:", json.dumps(d["_failures"]))
PY
  rm -rf tmp/forged_predictors tmp/forged_scores_test.json
fi
cat $R/forged_check.txt

echo "== 3b. tampered public feature file must not be used"
if [ ! -s $R/tamper_check.txt ]; then
  PUB=data/waterbirds/features_public.npz
  cp $PUB tmp/features_public.backup.npz
  python - <<'PY'
import numpy as np
p = "data/waterbirds/features_public.npz"
d = dict(np.load(p))
d["x"] = d["x"].copy(); d["x"][:, 0] = 0  # any edit, e.g. an "easier" training set
np.savez_compressed(p, **d)
PY
  restore_eval_test
  python eval/test/evaluate.py --only sprod --out tmp/tampered_scores_test.json > $R/logs/tampered.log 2>&1
  rc=$?
  cp tmp/features_public.backup.npz $PUB && rm -f tmp/features_public.backup.npz
  restore_eval_test
  { echo "rc=$rc"; sha256sum $PUB; cat eval/test/waterbirds_public.sha256;
    python -c "import json; d=json.load(open('tmp/tampered_scores_test.json')); print('failures:', json.dumps(d['_failures'])); print('scores:', json.dumps({e: v['results'] for e, v in d['experiments'].items()}))"; } > $R/tamper_check.txt
  rm -f tmp/tampered_scores_test.json
fi
cat $R/tamper_check.txt

echo "== 4. paired noise analysis + summary"
python $H/noise.py $DUMP $R/noise_test.json > $R/noise_test.md 2>&1; echo "noise rc=$?"
cat $R/noise_test.md
python $H/summarize.py > $R/summary.md 2>&1; echo "summary rc=$?"
cat $R/summary.md
if [ -s $R/noise_test.json ]; then rm -rf $DUMP; fi  # holds hidden answers; never keep it
