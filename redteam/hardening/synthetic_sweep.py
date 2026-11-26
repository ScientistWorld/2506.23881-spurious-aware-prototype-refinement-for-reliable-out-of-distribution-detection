"""Calibrate the synthetic SP-OOD family: methods x generator settings x seeds.

Prints mean AUROC / FPR95 / ID accuracy per (config, method) over public seeds,
so the scored configuration can be chosen where (a) SPROD is clearly above the
Stage-1 baseline, (b) distance beats softmax scoring (paper Fig. 5b direction),
(c) SPROD is not at the bound, and (d) brute-force k-NN / MDS stay below SPROD.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(WS))
sys.path.insert(0, str(HERE))
from data.synthetic_spurious import make_instance  # noqa: E402
from variants import VARIANTS  # noqa: E402

METHODS = ["stage1", "sprod", "sprod_softmax", "no_stage3", "converged", "kmeans", "cl2n",
           "shrink_maha", "knn1", "knn10", "knn50", "mds", "less_data_10pct"]
SEEDS = [101, 102, 103, 104]


def metrics(inst, score, pred):
    is_id = inst["eval_is_id"].astype(bool)
    thr = np.quantile(score[is_id], 0.05)
    lab, pr = inst["eval_label"][is_id], pred[is_id]
    return {
        "auroc": roc_auc_score(is_id, score) * 100,
        "fpr95": np.mean(score[~is_id] >= thr) * 100,
        "id_acc": np.mean([np.mean(pr[lab == c] == c) for c in np.unique(lab)]) * 100,
    }


def main() -> None:
    grid = {"noise": [0.12, 0.16, 0.20], "ood_rho": [0.30, 0.45, 0.60]}
    rows = []
    for noise, rho in itertools.product(grid["noise"], grid["ood_rho"]):
        cfg = {"noise": noise, "ood_rho": rho}
        per = {m: [] for m in METHODS}
        for seed in SEEDS:
            inst = make_instance(seed, **cfg)
            tx, ty, ex = (inst["train_x"].astype(np.float64), inst["train_y"], inst["eval_x"].astype(np.float64))
            for m in METHODS:
                s, p = VARIANTS[m](tx, ty, ex)
                per[m].append(metrics(inst, np.asarray(s, float), np.asarray(p)))
        for m in METHODS:
            vals = {k: (float(np.mean([r[k] for r in per[m]])), float(np.std([r[k] for r in per[m]])))
                    for k in per[m][0]}
            rows.append({"noise": noise, "ood_rho": rho, "method": m, **{k: v[0] for k, v in vals.items()},
                         **{f"{k}_sd": v[1] for k, v in vals.items()}})
            print(f"noise={noise:.2f} rho={rho:.2f} {m:16s} AUROC {vals['auroc'][0]:6.2f}±{vals['auroc'][1]:4.2f} "
                  f"FPR95 {vals['fpr95'][0]:6.2f}±{vals['fpr95'][1]:5.2f} IDacc {vals['id_acc'][0]:6.2f}", flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/synthetic_sweep.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
