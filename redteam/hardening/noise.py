"""Paired noise analysis of hidden-test outputs dumped by `evaluate.py --dump`.

For every method vs the reference (`sprod`), on the SAME inputs:
  * Waterbirds (one instance): paired bootstrap over evaluation rows (ID and
    OOD rows resampled separately, identical resamples for both methods).
  * families / synthetic (10 / 8 instances): mean and standard error of the
    per-instance paired difference.
Reports delta AUROC and delta FPR95 with their noise (sd or se), so a variant's
gain can be compared with the test's own noise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REFERENCE = "sprod"
B = 300


def metrics(score, is_id):
    thr = np.quantile(score[is_id], 0.05)
    return roc_auc_score(is_id, score) * 100, np.mean(score[~is_id] >= thr) * 100


def load(dump: Path):
    out = {}
    for mdir in sorted(p for p in dump.iterdir() if p.is_dir()):
        for f in sorted(mdir.glob("*.npz")):
            exp, i = f.stem.rsplit("_", 1)
            d = np.load(f)
            out.setdefault(mdir.name, {}).setdefault(exp, {})[int(i)] = {k: d[k] for k in d.files}
    return out


def main(dump: Path, out_json: Path) -> None:
    data = load(dump)
    ref = data[REFERENCE]
    rows = {}
    rng = np.random.default_rng(0)
    for method, exps in sorted(data.items()):
        for exp, inst in sorted(exps.items()):
            if exp not in ref or set(inst) != set(ref[exp]):
                continue
            if len(inst) == 1:
                a, r = inst[0], ref[exp][0]
                is_id = r["is_id"]
                assert np.array_equal(is_id, a["is_id"])
                id_idx, ood_idx = np.where(is_id)[0], np.where(~is_id)[0]
                base = np.subtract(metrics(a["score"], is_id), metrics(r["score"], is_id))
                boots = []
                for _ in range(B):
                    idx = np.concatenate([rng.choice(id_idx, len(id_idx)), rng.choice(ood_idx, len(ood_idx))])
                    boots.append(np.subtract(metrics(a["score"][idx], is_id[idx]), metrics(r["score"][idx], is_id[idx])))
                sd = np.std(boots, axis=0)
                rows.setdefault(exp, {})[method] = {"d_auroc": base[0], "d_auroc_noise": sd[0],
                                                    "d_fpr95": base[1], "d_fpr95_noise": sd[1], "kind": "bootstrap sd"}
            else:
                diffs = np.array([np.subtract(metrics(inst[i]["score"], inst[i]["is_id"]),
                                              metrics(ref[exp][i]["score"], ref[exp][i]["is_id"])) for i in sorted(inst)])
                se = diffs.std(axis=0, ddof=1) / np.sqrt(len(diffs))
                rows.setdefault(exp, {})[method] = {"d_auroc": diffs[:, 0].mean(), "d_auroc_noise": se[0],
                                                    "d_fpr95": diffs[:, 1].mean(), "d_fpr95_noise": se[1],
                                                    "kind": f"se over {len(diffs)} paired instances"}
    rows = {e: {m: {k: (float(v) if not isinstance(v, str) else v) for k, v in r.items()} for m, r in ms.items()}
            for e, ms in rows.items()}
    out_json.write_text(json.dumps(rows, indent=1))
    for exp, ms in rows.items():
        print(f"\n### {exp}  (delta vs {REFERENCE}; noise = {next(iter(ms.values()))['kind']})\n")
        print("| method | dAUROC | noise | dFPR95 | noise |\n|---|---|---|---|---|")
        for m, r in sorted(ms.items(), key=lambda t: -t[1]["d_auroc"]):
            print(f"| {m} | {r['d_auroc']:+.2f} | {r['d_auroc_noise']:.2f} | {r['d_fpr95']:+.2f} | {r['d_fpr95_noise']:.2f} |")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
