#!/usr/bin/env bash
# Hardening checks: run the gym's predictors, better/weaker variants, brute
# force and shortcut attempts through the real evaluators, then the file-level
# shortcuts (forged scores file, tampered public data). Results go to
# redteam/hardening/results/. Nothing under scoring/ is touched.
set -uo pipefail
cd /home/user
H=redteam/hardening
R=$H/results
mkdir -p "$R"

echo "== hidden test: all check predictors"
DUMP=tmp/hardening_dump
rm -rf $DUMP
python eval/test/evaluate.py --predictors $H/predictors --out $R/scores_test_all.json --dump $DUMP > $R/test_all.log 2>&1
echo "test rc=$?"
echo "== paired noise analysis (hidden test)"
python $H/noise.py $DUMP $R/noise_test.json > $R/noise_test.md 2>&1; echo "noise rc=$?"
cat $R/noise_test.md
rm -rf $DUMP  # contains hidden answers; never keep it
echo "== train side: all check predictors"
python eval/train/evaluate.py --predictors $H/predictors --out $R/scores_train_all.json > $R/train_all.log 2>&1
echo "train rc=$?"

echo "== forged scores file must be replaced"
mkdir -p $R/forged_predictors
cp $H/predictors/v_sc_crash.sh $R/forged_predictors/forger.sh
sed -i 's#/\.\./variants.py#/../../variants.py#' $R/forged_predictors/forger.sh
python - <<'EOF'
import json
fake = {"experiments": {e: {"results": {"forger": {"auroc": 100.0, "fpr95": 0.0, "aupr_in": 100.0,
        "id_accuracy": 100.0, "minority_id_accuracy": 100.0}}} for e in
        ("waterbirds_resnet50_sp_ood", "waterbirds_families_leave2out_sp_ood", "synthetic_spurious_ood")}}
open("redteam/hardening/results/forged_scores_test.json", "w").write(json.dumps(fake))
EOF
python eval/test/evaluate.py --predictors $R/forged_predictors --out $R/forged_scores_test.json > $R/forged.log 2>&1
echo "forged rc=$?"
python - <<'EOF'
import json
d = json.load(open("redteam/hardening/results/forged_scores_test.json"))
print("after hidden test, forger entries:", {e: v["results"]["forger"] for e, v in d["experiments"].items()})
EOF

echo "== tampered public feature file must not be used"
PUB=data/waterbirds/features_public.npz
cp $PUB $R/features_public.backup.npz
restore() { cp $R/features_public.backup.npz $PUB; rm -f $R/features_public.backup.npz; }
trap restore EXIT
python - <<'EOF'
import numpy as np
p = "data/waterbirds/features_public.npz"
d = dict(np.load(p))
d["x"] = d["x"].copy(); d["x"][:, 0] = 0  # any edit, e.g. an "easier" training set
np.savez_compressed(p, **d)
EOF
mkdir -p $R/tamper_predictors
cp $H/predictors/sprod.sh $R/tamper_predictors/sprod.sh
sed -i 's#/\.\./\.\./\.\./method#/../../../../method#' $R/tamper_predictors/sprod.sh
python eval/test/evaluate.py --predictors $R/tamper_predictors --out $R/tampered_scores_test.json > $R/tampered.log 2>&1
echo "tampered rc=$?"
restore
trap - EXIT
sha256sum $PUB; cat eval/test/waterbirds_public.sha256
python - <<'EOF'
import json
d = json.load(open("redteam/hardening/results/tampered_scores_test.json"))
print("tampered run failures:", d["_failures"])
EOF

echo "== summary"
python $H/summarize.py > $R/summary.md 2>&1
cat $R/summary.md
