#!/usr/bin/env bash
# Hardening job 1: build the Waterbirds/Places ResNet-50 features, calibrate the
# synthetic family, score the gym's predictors on both sides, and run every
# hardening check (variants, brute force, shortcuts) through the evaluators.
set -uo pipefail
cd /home/user
mkdir -p redteam/hardening/results
R=redteam/hardening/results

python -c "import torch, torchvision, pyarrow, PIL, sklearn, numpy; print('torch', torch.__version__, 'tv', torchvision.__version__, 'numpy', numpy.__version__, 'sklearn', sklearn.__version__)"
echo "nproc=$(nproc)"

if [ ! -s data/downloads/waterbirds_features/all_features.npz ]; then
  time python data/waterbirds/extract_features.py 2>&1 | tail -40
fi
python eval/test/build_waterbirds_split.py

echo "== synthetic sweep"
time python redteam/hardening/synthetic_sweep.py > $R/synthetic_sweep.log 2>&1
echo "sweep rc=$?"; cat $R/synthetic_sweep.log

echo "== gym predictors"
time bash scripts/evaluate_train.sh > $R/eval_train.log 2>&1; echo "train rc=$?"
bash scripts/evaluate.sh > /dev/null 2>&1; echo "scores.json rc=$?"
time bash scripts/evaluate_test.sh > $R/eval_test.log 2>&1; echo "test rc=$?"
python - <<'EOF'
import json
for side in ("train", "test"):
    d = json.load(open(f"scoring/scores_{side}.json"))
    print(f"--- {side}  failures={d['_failures']}")
    for e, v in d["experiments"].items():
        for m, r in sorted(v["results"].items()):
            print(f"{e:40s} {m:18s} " + " ".join(f"{k}={x:7.2f}" for k, x in sorted(r.items())))
EOF

echo "== hardening checks"
time bash redteam/hardening/run_checks.sh

echo "== validate"
python validate.py --post-design
