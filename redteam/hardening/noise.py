"""Paired noise analysis of hidden-test outputs dumped by `evaluate.py --dump`.

Every method is compared with the reference (`sprod`) on the SAME inputs:
  * Waterbirds (one instance): paired bootstrap over evaluation rows (ID and
    OOD rows resampled separately, identical resamples for both methods);
  * families / synthetic (40 / 8 instances): mean and standard error of the
    per-instance paired difference.
For each experiment it reports the paired delta of every scored metric and of
the weighted composite  sum_k |coef_k| * improvement_k  (native units, the
improvement taken in each metric's better direction, coefficients from
scoring/reference.json), with its noise; the total over experiments uses the
experiment weights, noise added in quadrature. A method "beats the reference
beyond noise" when its total composite delta exceeds 2 x its noise.
The composite is computed on raw outputs, so it ignores the evaluator's
pass/fail rules (floor, batch-independence); summarize.py reports those.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

WS = Path(__file__).resolve().parents[2]
REF = json.loads((WS / "scoring/reference.json").read_text())["experiments"]
REFERENCE = "sprod"
B = 200
METRICS = ("auroc", "fpr95", "aupr_in", "id_accuracy", "minority_id_accuracy")


def metrics(score, pred, is_id, label, minority):
    thr = np.quantile(score[is_id], 0.05)
    lab, pr, mino = label[is_id], pred[is_id], minority[is_id]
    classes = np.unique(lab)
    min_classes = [c for c in classes if np.any(mino & (lab == c))]
    return np.array([
        roc_auc_score(is_id, score) * 100.0,
        np.mean(score[~is_id] >= thr) * 100.0,
        average_precision_score(is_id, score) * 100.0,
        np.mean([np.mean(pr[lab == c] == c) for c in classes]) * 100.0,
        np.mean([np.mean(pr[mino & (lab == c)] == c) for c in min_classes]) * 100.0,
    ])


def composite_weights(exp: str) -> np.ndarray:
    m = REF[exp]["metrics"]
    return np.array([abs(float(m[k]["coefficient"])) * (1.0 if m[k]["higher_is_better"] else -1.0)
                     for k in METRICS])


def load(dump: Path):
    out = {}
    for mdir in sorted(p for p in dump.iterdir() if p.is_dir()):
        for f in sorted(mdir.glob("*.npz")):
            exp, i = f.stem.rsplit("_", 1)
            with np.load(f) as d:
                out.setdefault(mdir.name, {}).setdefault(exp, {})[int(i)] = {k: d[k] for k in d.files}
    return out


def main(dump: Path, out_json: Path) -> None:
    data = load(dump)
    ref = data[REFERENCE]
    rows: dict[str, dict] = {}
    rng = np.random.default_rng(0)
    for method, exps in sorted(data.items()):
        per_exp = {}
        for exp, inst in sorted(exps.items()):
            if exp not in ref or exp not in REF or set(inst) != set(ref[exp]):
                continue
            cw = composite_weights(exp)
            if len(inst) == 1:
                a, r = inst[0], ref[exp][0]
                assert np.array_equal(r["is_id"], a["is_id"])
                is_id, label, mino = r["is_id"], r["label"], r["minority"]
                delta = metrics(a["score"], a["pred"], is_id, label, mino) - metrics(r["score"], r["pred"], is_id, label, mino)
                id_idx, ood_idx = np.where(is_id)[0], np.where(~is_id)[0]
                boots = []
                for _ in range(B):
                    idx = np.concatenate([rng.choice(id_idx, len(id_idx)), rng.choice(ood_idx, len(ood_idx))])
                    args = (is_id[idx], label[idx], mino[idx])
                    boots.append(metrics(a["score"][idx], a["pred"][idx], *args) - metrics(r["score"][idx], r["pred"][idx], *args))
                boots = np.array(boots)
                noise = boots.std(axis=0)
                comp, comp_noise = float(delta @ cw), float((boots @ cw).std())
                kind = "bootstrap sd"
            else:
                diffs = np.array([
                    metrics(inst[i]["score"], inst[i]["pred"], inst[i]["is_id"], inst[i]["label"], inst[i]["minority"])
                    - metrics(ref[exp][i]["score"], ref[exp][i]["pred"], ref[exp][i]["is_id"], ref[exp][i]["label"],
                              ref[exp][i]["minority"])
                    for i in sorted(inst)
                ])
                delta = diffs.mean(axis=0)
                noise = diffs.std(axis=0, ddof=1) / np.sqrt(len(diffs))
                c = diffs @ cw
                comp, comp_noise = float(c.mean()), float(c.std(ddof=1) / np.sqrt(len(c)))
                kind = f"se over {len(diffs)} paired instances"
            per_exp[exp] = {
                "delta": dict(zip(METRICS, map(float, delta))),
                "noise": dict(zip(METRICS, map(float, noise))),
                "composite": comp, "composite_noise": comp_noise, "kind": kind,
            }
        if per_exp:
            total = sum(float(REF[e]["weight"]) * v["composite"] for e, v in per_exp.items())
            total_noise = float(np.sqrt(sum((float(REF[e]["weight"]) * v["composite_noise"]) ** 2
                                            for e, v in per_exp.items())))
            rows[method] = {"experiments": per_exp, "total": total, "total_noise": total_noise,
                            "complete": set(per_exp) == set(REF)}
    out_json.write_text(json.dumps(rows, indent=1))

    exps = list(REF)
    short = {"waterbirds_resnet50_sp_ood": "WB", "waterbirds_families_leave2out_sp_ood": "FAM",
             "synthetic_spurious_ood": "SYN"}
    print(f"\n### Paired composite delta vs `{REFERENCE}` (raw units; weights x |coef| x improvement)\n")
    print("| method | " + " | ".join(f"{short.get(e, e)} composite" for e in exps)
          + " | total | 2x noise | beyond noise? |")
    print("|---|" + "---|" * (len(exps) + 3))
    for m, r in sorted(rows.items(), key=lambda t: -t[1]["total"]):
        cells = []
        for e in exps:
            v = r["experiments"].get(e)
            cells.append(f"{v['composite']:+.2f} ± {v['composite_noise']:.2f}" if v else "—")
        verdict = "n/a" if m == REFERENCE else ("**higher**" if r["total"] > 2 * r["total_noise"]
                                                 else ("lower" if r["total"] < -2 * r["total_noise"] else "tie"))
        print(f"| {m} | " + " | ".join(cells) + f" | {r['total']:+.2f} | {2 * r['total_noise']:.2f} | {verdict} |")
    for e in exps:
        kind = next((r["experiments"][e]["kind"] for r in rows.values() if e in r["experiments"]), "")
        print(f"\n### {e}: paired metric deltas vs `{REFERENCE}` (noise = {kind})\n")
        print("| method | dAUROC | dFPR95 | dAUPR-in | dID-acc | dminority-acc |\n|---|---|---|---|---|---|")
        for m, r in sorted(rows.items(), key=lambda t: -t[1]["experiments"].get(e, {"composite": -1e9})["composite"]):
            v = r["experiments"].get(e)
            if v is None:
                continue
            print(f"| {m} | " + " | ".join(f"{v['delta'][k]:+.2f} ± {v['noise'][k]:.2f}" for k in METRICS) + " |")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
