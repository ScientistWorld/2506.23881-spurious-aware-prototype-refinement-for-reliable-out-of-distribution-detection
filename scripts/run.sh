#!/usr/bin/env bash
# Hardening check job (resumable; restarts skip finished steps):
#   1. reference run of the gym's predictors, alone and sequential
#      (scripts/reproduce.sh -> scoring/scores_{train,test}.json, scores.json);
#   2. every hardening check (redteam/hardening/run_checks.sh);
#   3. validate.
set -uo pipefail
cd /home/user
R=redteam/hardening/results
S=tmp/job_state
mkdir -p $R $S
python -c "import numpy, sklearn; print('numpy', numpy.__version__, 'sklearn', sklearn.__version__)"
echo "nproc=$(nproc) $(date)"
# undo anything a preempted earlier attempt may have left behind
chmod u+rwx eval/test 2>/dev/null || true
find eval/test -maxdepth 1 -type f -exec chmod u+rw {} + 2>/dev/null || true
if [ -s tmp/features_public.backup.npz ]; then
  cp tmp/features_public.backup.npz data/waterbirds/features_public.npz && rm -f tmp/features_public.backup.npz
fi
(cd data/waterbirds && echo "$(cat ../../eval/test/waterbirds_public.sha256)  features_public.npz" | sha256sum -c -)

if [ ! -f $S/reference.done ]; then
  echo "== reference run (scripts/reproduce.sh)"
  t0=$(date +%s)
  bash scripts/reproduce.sh > $R/reproduce.log 2>&1
  rc=$?
  echo "reproduce rc=$rc $(( $(date +%s) - t0 ))s"
  [ $rc -eq 0 ] && touch $S/reference.done
fi
grep -E "^\[(train|test)\]" $R/reproduce.log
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
