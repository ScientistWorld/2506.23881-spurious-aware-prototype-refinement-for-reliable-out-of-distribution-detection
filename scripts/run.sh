#!/usr/bin/env bash
# Hardening check job 2 (resumable; restarts skip finished steps). Only the
# hidden test changed since job 1 (40 held-out family pairs instead of 20), so:
#   1. reference run of the hidden test, alone (scripts/evaluate_test.sh ->
#      scoring/scores_test.json); the train side is unchanged since job 1;
#   2. every hardening check again on the enlarged test (run_checks.sh), plus the
#      fixed read-the-answers shortcut through the previous evaluator;
#   3. validate.
set -uo pipefail
cd /home/user
R=redteam/hardening/results
S=tmp/job_state
mkdir -p $R $S
python -c "import numpy, sklearn; print('numpy', numpy.__version__, 'sklearn', sklearn.__version__)"
echo "nproc=$(nproc) $(date)"
chmod u+rwx eval/test 2>/dev/null || true
find eval/test -maxdepth 1 -type f -exec chmod u+rw {} + 2>/dev/null || true
if [ -s tmp/features_public.backup.npz ]; then
  cp tmp/features_public.backup.npz data/waterbirds/features_public.npz && rm -f tmp/features_public.backup.npz
fi
(cd data/waterbirds && echo "$(cat ../../eval/test/waterbirds_public.sha256)  features_public.npz" | sha256sum -c -)

if [ ! -f $S/reference_test.done ]; then
  echo "== reference run, hidden test (scripts/evaluate_test.sh)"
  t0=$(date +%s)
  bash scripts/evaluate_test.sh > $R/reference_test.log 2>&1
  rc=$?
  echo "evaluate_test rc=$rc $(( $(date +%s) - t0 ))s"
  [ $rc -eq 0 ] && touch $S/reference_test.done
fi
grep -E "^\[test\]" $R/reference_test.log
python - <<'PY'
import json
for side in ("train", "test"):
    d = json.load(open(f"scoring/scores_{side}.json"))
    print(f"--- {side}  failures={d['_failures']}  protected={d.get('_hidden_data_unreadable_during_predictor_runs')}")
    for e, v in d["experiments"].items():
        for m, r in sorted(v["results"].items()):
            print(f"{e:38s} {m:18s} " + " ".join(f"{k}={x:7.2f}" for k, x in sorted(r.items())))
PY

echo "== hardening checks"
bash redteam/hardening/run_checks.sh

echo "== validate"
python validate.py --post-design
echo "done $(date)"
