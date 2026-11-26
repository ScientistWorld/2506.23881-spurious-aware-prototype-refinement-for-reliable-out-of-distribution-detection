#!/usr/bin/env bash
# Hardening job 2: reference run of the gym's predictors (alone, sequential),
# then every hardening check (variants, brute force, shortcuts, paired noise).
set -uo pipefail
cd /home/user
R=redteam/hardening/results
mkdir -p $R
python -c "import numpy, sklearn; print('numpy', numpy.__version__, 'sklearn', sklearn.__version__)"
echo "nproc=$(nproc)"

echo "== reference run (scripts/reproduce.sh)"
time bash scripts/reproduce.sh > $R/reproduce.log 2>&1
echo "reproduce rc=$?"
grep -E "^\[(train|test)\]" $R/reproduce.log
python - <<'EOF'
import json
for side in ("train", "test"):
    d = json.load(open(f"scoring/scores_{side}.json"))
    print(f"--- {side}  failures={d['_failures']}")
    for e, v in d["experiments"].items():
        for m, r in sorted(v["results"].items()):
            print(f"{e:38s} {m:18s} " + " ".join(f"{k}={x:7.2f}" for k, x in sorted(r.items())))
EOF

echo "== hardening checks"
time bash redteam/hardening/run_checks.sh

echo "== validate"
python validate.py --post-design
