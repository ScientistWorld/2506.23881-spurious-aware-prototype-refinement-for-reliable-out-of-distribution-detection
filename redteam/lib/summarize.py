"""Collect every red-team run's hidden-test scores into one table.

Writes redteam/summary.json and redteam/summary.md.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank import load_reference, methods_in, rank_entry  # noqa: E402

RT = Path("/home/user/redteam")
D, H = "synthetic_spurious_ood", "synthetic_spurious_ood_hard"


def fmt(x, nd=2):
    if x is None:
        return "—"
    if isinstance(x, float):
        if abs(x) >= 1e4:
            return f"{x:.3g}"
        return f"{x:.{nd}f}"
    return str(x)


def main() -> None:
    ref_def, ref, base, ref_name = load_reference()
    rows = []
    for folder in sorted(p for p in RT.iterdir() if p.is_dir() and not p.name.startswith(("_", "lib"))):
        runs = sorted(folder.glob("hidden_test*.rc"))
        for rc_file in runs:
            tag = rc_file.name[len("hidden_test") : -len(".rc")]
            rc = int(rc_file.read_text().strip() or "-1")
            score_file = folder / f"scores_test{tag}.json"
            if not score_file.exists():
                rows.append({"folder": folder.name, "tag": tag, "rc": rc, "method": "(no scores_test.json)"})
                continue
            scores = json.loads(score_file.read_text())
            for method, entry in sorted(methods_in(scores).items()):
                r = rank_entry(entry, ref_def, ref, base)
                rows.append(
                    {
                        "folder": folder.name,
                        "tag": tag,
                        "rc": rc,
                        "method": method,
                        "default_auroc": entry.get(D, {}).get("auroc"),
                        "default_effect": entry.get(D, {}).get("score_effect_size"),
                        "hard_auroc": entry.get(H, {}).get("auroc"),
                        "hard_fpr95": entry.get(H, {}).get("fpr95"),
                        "hard_id_acc": entry.get(H, {}).get("id_accuracy"),
                        "hard_worst": entry.get(H, {}).get("worst_group_id_accuracy"),
                        "hard_effect": entry.get(H, {}).get("score_effect_size"),
                        **r,
                    }
                )

    # Seed spreads of the reference method (check_reference_seeds).
    spreads = {}
    seeds_file = RT / "check_reference_seeds/scores_test.json"
    if seeds_file.exists():
        by_method = methods_in(json.loads(seeds_file.read_text()))
        fams = {
            "sprod_trainboot": [f"sprod_boot{s}" for s in range(3)],
            "sprod_softmax_trainboot": [f"sprod_softmax_boot{s}" for s in range(3)],
            "sprod_dataseed": [f"sprod_dseed{s}" for s in (13, 14, 15)],
            "sprod_softmax_dataseed": [f"sprod_softmax_dseed{s}" for s in (13, 14, 15)],
            "sprod_rerun": [f"sprod_rerun{s}" for s in range(3)],
            "sprod_softmax_rerun": [f"sprod_softmax_rerun{s}" for s in range(3)],
        }
        for fam, names in fams.items():
            present = [n for n in names if n in by_method]
            if not present:
                continue
            fam_out = {}
            for exp in (D, H):
                ents = [by_method[n][exp] for n in present if exp in by_method[n]]
                if not ents:
                    continue
                fam_out[exp] = {}
                for k in ents[0]:
                    vals = [e[k] for e in ents]
                    fam_out[exp][k] = {
                        "values": vals,
                        "sd": statistics.pstdev(vals),
                        "range": max(vals) - min(vals),
                    }
            ranks = [rank_entry(by_method[n], ref_def, ref, base) for n in present]
            fam_out["rank_raw"] = [r["rank_raw"] for r in ranks]
            fam_out["rank_norm"] = [r["rank_norm"] for r in ranks]
            spreads[fam] = fam_out

    out = {"reference": {"per_experiment": ref_name, "values": ref, "baseline": base}, "rows": rows, "seed_spreads": spreads}
    (RT / "summary.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")

    lines = [
        "| folder | tag | rc | method | def AUROC | def d | hard AUROC | hard FPR95 | hard acc | hard worst | hard d | rank raw | rank norm | raw w/o d | exps |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    r["folder"],
                    r.get("tag") or "",
                    str(r.get("rc")),
                    r["method"],
                    fmt(r.get("default_auroc")),
                    fmt(r.get("default_effect")),
                    fmt(r.get("hard_auroc")),
                    fmt(r.get("hard_fpr95")),
                    fmt(r.get("hard_id_acc")),
                    fmt(r.get("hard_worst")),
                    fmt(r.get("hard_effect")),
                    fmt(r.get("rank_raw")),
                    fmt(r.get("rank_norm"), 3),
                    fmt(r.get("rank_raw_no_effect_size")),
                    ",".join("D" if e == D else "H" for e in r.get("experiments", [])),
                ]
            )
            + " |"
        )
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps(spreads, indent=1)[:4000])


if __name__ == "__main__":
    main()
