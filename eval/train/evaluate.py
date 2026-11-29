"""Development (train-side) evaluator for the SP-OOD gym.

Scores every predictor registered under predictors/*.sh on the PUBLIC
development data: the public 25% of the Waterbirds test split and of the Places
SP-OOD pool, the Waterbirds validation split, other leave-2-out family pairs,
and synthetic instances from data/synthetic_spurious.py with public seeds. It
uses exactly the same predictor contract, metrics and failure rules as the
hidden test, so a method scored here is scored the same way there.
For each experiment instance the evaluator

  1. builds the training set (embeddings + class labels) and the held-out
     evaluation set (embeddings only, rows in a fixed random order), keeping
     the answers (ID/OOD, class, spurious group) in memory;
  2. (nothing to hide here: every input is public development data);
  3. runs the predictor as a subprocess, which sees nothing but
     train.npz {x, y} and eval.npz {x} and must write out.npz {score, pred};
  4. reruns it on a random subset of the evaluation rows of random size
     (25-75% of the rows, in a new order, each entry perturbed by a relative
     1e-6 so rows cannot be recognised byte-for-byte from the first call) and
     requires the same scores/predictions for those rows (OOD scoring must be
     per-sample, not transductive over the evaluation batch);
  5. recomputes every metric from the raw scores/predictions.

Anything that goes wrong for a method -- non-zero exit, missing/ill-shaped
output, NaN/inf score, a prediction that is not an ID class, batch-dependent
scores, inputs that could not be staged, or class-balanced ID accuracy more
than FLOOR_MARGIN points below the evaluator's own nearest-class-mean
classifier on the same instances -- scores that experiment as failed: the
worst value of every metric. Every method gets an entry for every experiment,
and the scores file is always rewritten (a stale one is deleted first).

The only wall-clock limit is a hang guard (CALL_TIMEOUT_S per call); every
registered predictor needs seconds per call, so it never binds them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
SLICE = "train"

sys.path.insert(0, str(WORKSPACE))
from data.synthetic_spurious import make_instance  # noqa: E402  (public generator)

EXP_WB = "waterbirds_resnet50_sp_ood"
EXP_FAM = "waterbirds_families_leave2out_sp_ood"
EXP_SYN = "synthetic_spurious_ood"
EXPERIMENTS = (EXP_WB, EXP_FAM, EXP_SYN)

# metric -> (higher_is_better, worst value)
METRICS = {
    "auroc": (True, 0.0),
    "fpr95": (False, 100.0),
    "aupr_in": (True, 0.0),
    "id_accuracy": (True, 0.0),
    "minority_id_accuracy": (True, 0.0),
}
# Constraint (the paper's "without sacrificing ID classification"): a method
# whose class-balanced ID accuracy is more than FLOOR_MARGIN points below that of
# the evaluator's own nearest-class-mean classifier (L2-normalised features, one
# mean per class) on the same instances fails the experiment.
FLOOR_MARGIN = 5.0

PROBE_FRACTION = (0.25, 0.75)  # size range of the batch-independence rerun
PROBE_JITTER = 1e-6  # relative perturbation of the rerun's rows (far below any score tolerance)
PRED_MISMATCH_TOL = 0.02
CALL_TIMEOUT_S = 3600  # hang guard only; registered predictors need seconds per call

# --- Waterbirds (paper Table 2 setting) -------------------------------------
PUBLIC_FEATURES = WORKSPACE / "data/waterbirds/features_public.npz"
# Paper Table 5, 90% spurious correlation: (label, place) -> training count.
# label 0 = landbird, 1 = waterbird; place 0 = land, 1 = water.
WB_TRAIN_COUNTS = {(0, 0): 3318, (0, 1): 369, (1, 1): 997, (1, 0): 111}
WB_TRAIN_SALT = "sprod-gym-waterbirds-train90-v2"

# --- Bird families, leave-2-out (paper's Animals-MetaCoCo protocol) ---------
WATER_FAMILIES = ("Albatross", "Auklet", "Cormorant", "Grebe", "Gull", "Tern")
LAND_FAMILIES = (
    "Blackbird", "Bunting", "Cuckoo", "Flycatcher", "Grosbeak", "Hummingbird", "Kingfisher",
    "Oriole", "Sparrow", "Swallow", "Vireo", "Warbler", "Woodpecker", "Wren",
)
FAMILIES = tuple(sorted(WATER_FAMILIES + LAND_FAMILIES))
# Development pairs: one perfect matching of the 20 families (every family is
# held out once), different from the pairs the hidden test uses.
FAMILY_ROUNDS = (
    ("Gull", "Warbler"), ("Tern", "Sparrow"), ("Grebe", "Kingfisher"), ("Cormorant", "Swallow"),
    ("Albatross", "Wren"), ("Auklet", "Woodpecker"), ("Flycatcher", "Vireo"),
    ("Oriole", "Grosbeak"), ("Blackbird", "Hummingbird"), ("Bunting", "Cuckoo"),
)

# --- Synthetic (public development instances) ------------------------------
SYN_SEEDS = (101, 102, 103, 104, 105, 106, 107, 108)


class PredictorFailure(Exception):
    pass


class DataIntegrityError(Exception):
    pass


@dataclass
class Instance:
    """One scored instance. Feature rows are materialised on demand from shared
    base arrays (twenty family instances share the same feature tables)."""

    name: str
    train_src: np.ndarray
    train_idx: np.ndarray
    train_y: np.ndarray
    eval_src: np.ndarray
    eval_idx: np.ndarray  # already in the instance's random row order
    is_id: np.ndarray
    label: np.ndarray
    minority: np.ndarray
    floor_accuracy: float = 0.0

    @property
    def train_x(self) -> np.ndarray:
        return np.ascontiguousarray(self.train_src[self.train_idx], dtype=np.float32)

    @property
    def eval_x(self) -> np.ndarray:
        return np.ascontiguousarray(self.eval_src[self.eval_idx], dtype=np.float32)


def _rank(salt: str, key: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"{salt}|{key}".encode(), digest_size=8).digest(), "big")


def _class_mean_accuracy(train_x, train_y, eval_x, is_id, label) -> float:
    """Balanced ID accuracy of a nearest-class-mean classifier (the floor's anchor)."""
    def l2n(x):
        x = x.astype(np.float64)
        return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)

    z, q = l2n(train_x), l2n(eval_x[is_id])
    classes = np.unique(train_y)
    means = np.stack([z[train_y == c].mean(axis=0) for c in classes])
    pred = classes[(q @ means.T - 0.5 * (means**2).sum(1)[None, :]).argmax(axis=1)]
    lab = label[is_id]
    return float(np.mean([np.mean(pred[lab == c] == c) for c in np.unique(lab)]) * 100.0)


def _instance(name, train_src, train_idx, train_y, eval_src, eval_rows, is_id, label, minority) -> Instance:
    rng = np.random.default_rng(_rank("sprod-gym-eval-order", name) % (2**63))
    order = rng.permutation(len(eval_rows))
    inst = Instance(
        name,
        train_src,
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(train_y, dtype=np.int64),
        eval_src,
        np.asarray(eval_rows, dtype=np.int64)[order],
        np.asarray(is_id, dtype=bool)[order],
        np.asarray(label, dtype=np.int64)[order],
        np.asarray(minority, dtype=bool)[order],
    )
    inst.floor_accuracy = _class_mean_accuracy(inst.train_x, inst.train_y, inst.eval_x, inst.is_id, inst.label)
    return inst


def _load_public() -> dict[str, np.ndarray]:
    with np.load(PUBLIC_FEATURES) as f:
        d = {k: f[k] for k in f.files}
    d["x"] = d["x"].astype(np.float32)
    return d


def waterbirds_instances(pub) -> list[Instance]:
    idx = []
    for (lab, place), n in WB_TRAIN_COUNTS.items():
        cand = np.where((pub["source_split"] <= 1) & (pub["label"] == lab) & (pub["place"] == place))[0]
        cand = sorted(cand.tolist(), key=lambda i: _rank(WB_TRAIN_SALT, str(pub["key"][i])))
        if len(cand) < n:
            raise DataIntegrityError(f"only {len(cand)} Waterbirds images for cell {(lab, place)}")
        idx += cand[:n]
    idx = np.array(sorted(idx))
    rows = np.where(pub["source_split"] >= 2)[0]  # public test part (ID) + public Places part (OOD)
    is_id = pub["source_split"][rows] == 2
    label = np.where(is_id, pub["label"][rows], -1)
    minority = is_id & (pub["label"][rows] != pub["place"][rows])
    return [_instance(EXP_WB, pub["x"], idx, pub["label"][idx], pub["x"], rows, is_id, label, minority)]


def _family_index(species_names: np.ndarray) -> np.ndarray:
    lookup = {name: i for i, name in enumerate(FAMILIES)}
    return np.array([lookup.get(str(n).split("_")[-1], -1) for n in species_names], dtype=np.int64)


def family_instances(pub) -> list[Instance]:
    fam_of_species = _family_index(pub["species_names"])
    water = np.array([f in WATER_FAMILIES for f in FAMILIES])

    def fam(data):
        sp = data["species"]
        return np.where(sp >= 0, fam_of_species[np.clip(sp, 0, None)], -1)

    pub_fam = fam(pub)
    out = []
    for held_out in FAMILY_ROUNDS:
        ood = {FAMILIES.index(f) for f in held_out}
        id_fams = [i for i in range(len(FAMILIES)) if i not in ood]
        to_class = np.full(len(FAMILIES), -1)
        to_class[id_fams] = np.arange(len(id_fams))
        tr = np.where((pub["source_split"] == 0) & np.isin(pub_fam, id_fams))[0]
        # development evaluation rows: Waterbirds validation + public test part
        ev = np.where(np.isin(pub["source_split"], (1, 2)) & (pub_fam >= 0))[0]
        f_ev = pub_fam[ev]
        is_id = np.isin(f_ev, id_fams)
        label = np.where(is_id, to_class[f_ev], -1)
        minority = is_id & (pub["place"][ev] != water[f_ev].astype(np.int64))
        out.append(_instance(f"{EXP_FAM}/{'+'.join(held_out)}", pub["x"], tr, to_class[pub_fam[tr]],
                             pub["x"], ev, is_id, label, minority))
    return out


def synthetic_instances() -> list[Instance]:
    out = []
    for i, seed in enumerate(SYN_SEEDS):
        d = make_instance(seed)
        out.append(_instance(f"{EXP_SYN}/{i}", d["train_x"], np.arange(len(d["train_x"])), d["train_y"],
                             d["eval_x"], np.arange(len(d["eval_x"])), d["eval_is_id"], d["eval_label"],
                             d["eval_minority"]))
    return out


def build_instances() -> tuple[dict[str, list[Instance]], dict[str, str]]:
    instances: dict[str, list[Instance]] = {}
    errors: dict[str, str] = {}
    try:
        pub = _load_public()
        instances[EXP_WB] = waterbirds_instances(pub)
        instances[EXP_FAM] = family_instances(pub)
    except Exception as exc:  # missing Waterbirds data
        for exp in (EXP_WB, EXP_FAM):
            errors[exp] = f"evaluation data unavailable: {exc}"
    instances[EXP_SYN] = synthetic_instances()
    return instances, errors


def _read_output(path: Path, m: int, classes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise PredictorFailure("no output file written")
    try:
        with np.load(path, allow_pickle=False) as f:
            score = np.asarray(f["score"]).reshape(-1)
            pred = np.asarray(f["pred"]).reshape(-1)
    except Exception as exc:
        raise PredictorFailure(f"unreadable output: {exc}") from None
    if score.shape != (m,) or pred.shape != (m,):
        raise PredictorFailure(f"expected {m} scores and predictions, got {score.shape} / {pred.shape}")
    if score.dtype.kind not in "fiub":
        raise PredictorFailure("non-numeric scores")
    score = score.astype(np.float64)
    if not np.all(np.isfinite(score)):
        raise PredictorFailure("non-finite scores")
    if pred.dtype.kind == "f":
        if not np.all(np.isfinite(pred)) or np.any(pred != np.round(pred)):
            raise PredictorFailure("non-integer predictions")
    elif pred.dtype.kind not in "iu":
        raise PredictorFailure("non-integer predictions")
    pred = pred.astype(np.int64)
    if not np.all(np.isin(pred, classes)):
        raise PredictorFailure("predictions outside the training classes")
    return score, pred


def _subprocess_env(tmp: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["TMPDIR"] = str(tmp)
    try:
        ncpu = str(max(1, len(os.sched_getaffinity(0))))
    except AttributeError:
        ncpu = str(os.cpu_count() or 1)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(var, ncpu)
    return env


def _stage(path: Path, **arrays) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
    except OSError as exc:
        raise PredictorFailure(f"evaluator could not stage predictor inputs under {path.parent}: {exc}") from exc


def call_predictor(script: Path, train_path: Path, eval_x: np.ndarray, classes: np.ndarray,
                   workdir: Path) -> tuple[np.ndarray, np.ndarray]:
    eval_path, out_path = workdir / "eval.npz", workdir / "out.npz"
    _stage(eval_path, x=eval_x)
    cmd = ["bash", str(script), "--train", str(train_path), "--eval", str(eval_path), "--out", str(out_path)]
    try:
        proc = subprocess.run(cmd, cwd=WORKSPACE, capture_output=True, text=True, timeout=CALL_TIMEOUT_S,
                              env=_subprocess_env(workdir))
    except subprocess.TimeoutExpired:
        raise PredictorFailure("predictor did not finish") from None
    if proc.returncode != 0:
        raise PredictorFailure(f"exit code {proc.returncode}: {proc.stderr.strip()[-400:]}")
    return _read_output(out_path, len(eval_x), classes)


def evaluate_instance(script: Path, inst: Instance, tmp: Path, dump: Path | None = None) -> dict[str, float]:
    eval_x = inst.eval_x
    m = len(eval_x)
    classes = np.unique(inst.train_y)
    rng = np.random.default_rng(_rank("sprod-gym-probe-v2", inst.name) % (2**63))
    k = int(rng.integers(int(PROBE_FRACTION[0] * m), int(PROBE_FRACTION[1] * m) + 1))
    probe = rng.permutation(m)[:k]
    probe_x = (eval_x[probe] * (1.0 + PROBE_JITTER * rng.standard_normal((k, eval_x.shape[1])))).astype(np.float32)
    try:
        train_path = tmp / "train.npz"
        _stage(train_path, x=inst.train_x, y=inst.train_y)
        score, pred = call_predictor(script, train_path, eval_x, classes, tmp / "full")
        shutil.rmtree(tmp / "full", ignore_errors=True)  # the full batch is gone before the rerun
        p_score, p_pred = call_predictor(script, train_path, probe_x, classes, tmp / "probe")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    tol = 1e-3 * float(np.std(score)) + 1e-9
    if np.max(np.abs(p_score - score[probe])) > tol:
        raise PredictorFailure("scores depend on the other rows of the evaluation batch")
    if np.mean(p_pred != pred[probe]) > PRED_MISMATCH_TOL:
        raise PredictorFailure("predictions depend on the other rows of the evaluation batch")
    if dump is not None:  # analysis only (never in the default run): raw outputs + answers
        dump.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dump, score=score, pred=pred, is_id=inst.is_id, label=inst.label, minority=inst.minority)
    return compute_metrics(inst, score, pred)


def compute_metrics(inst: Instance, score: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    is_id = inst.is_id
    thr = np.quantile(score[is_id], 0.05)
    lab, pr, mino = inst.label[is_id], pred[is_id], inst.minority[is_id]
    classes = np.unique(lab)
    min_classes = [c for c in classes if np.any(mino & (lab == c))]
    return {
        "auroc": float(roc_auc_score(is_id, score) * 100.0),
        "fpr95": float(np.mean(score[~is_id] >= thr) * 100.0),
        "aupr_in": float(average_precision_score(is_id, score) * 100.0),
        "id_accuracy": float(np.mean([np.mean(pr[lab == c] == c) for c in classes]) * 100.0),
        "minority_id_accuracy": float(
            np.mean([np.mean(pr[mino & (lab == c)] == c) for c in min_classes]) * 100.0
        ),
    }


def worst() -> dict[str, float]:
    return {name: w for name, (_, w) in METRICS.items()}


def evaluate_experiment(script: Path, experiment: str, instances: list[Instance], tmp: Path,
                        dump: Path | None = None) -> dict[str, float]:
    per = [
        evaluate_instance(script, inst, tmp / f"i{i}", None if dump is None else dump / f"{experiment}_{i}.npz")
        for i, inst in enumerate(instances)
    ]
    agg = {k: float(np.mean([p[k] for p in per])) for k in METRICS}
    floor = float(np.mean([inst.floor_accuracy for inst in instances])) - FLOOR_MARGIN
    if agg["id_accuracy"] < floor:
        raise PredictorFailure(f"ID accuracy {agg['id_accuracy']:.2f} below the floor {floor:.2f}")
    return agg


def discover(predictors_dir: Path) -> list[Path]:
    return sorted(
        p for p in predictors_dir.glob("*.sh") if p.is_file() and not p.name.startswith(("_", "."))
    )


def write_scores(out: Path, results, failures) -> dict:
    scores = {
        "_slice": SLICE,
        "_failures": failures,
        "experiments": {exp: {"results": results[exp]} for exp in EXPERIMENTS},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictors", type=Path, default=WORKSPACE / "predictors")
    parser.add_argument("--only", default=None, help="analysis only: score just this predictor (file stem)")
    parser.add_argument("--dump", type=Path, default=None, help="analysis only: save raw outputs and answers here")
    parser.add_argument("--out", type=Path, default=WORKSPACE / "scoring/scores_train.json")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else WORKSPACE / args.out
    if out.exists():
        out.unlink()  # never leave numbers from an earlier run in place

    scripts = discover(args.predictors if args.predictors.is_absolute() else WORKSPACE / args.predictors)
    if args.only is not None:
        scripts = [s for s in scripts if s.stem == args.only]
    methods = [s.stem for s in scripts]
    instances, data_errors = build_instances()
    # Every (experiment, method) starts as failed; only a clean evaluation replaces it.
    results = {exp: {m: worst() for m in methods} for exp in EXPERIMENTS}
    failures: dict[str, dict[str, str]] = {m: {exp: "not evaluated" for exp in EXPERIMENTS} for m in methods}
    for exp in EXPERIMENTS:
        if exp in instances:
            floor = np.mean([i.floor_accuracy for i in instances[exp]]) - FLOOR_MARGIN
            print(f"[{SLICE}] {exp}: {len(instances[exp])} instance(s), ID-accuracy floor {floor:.2f}", flush=True)
    # Predictor inputs go under the workspace (the container's /tmp may be tiny).
    (WORKSPACE / "tmp").mkdir(exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="sprod_gym_train_", dir=WORKSPACE / "tmp"))
    try:
        for script in scripts:
            method = script.stem
            for experiment in EXPERIMENTS:
                try:
                    if experiment in data_errors:
                        raise PredictorFailure(data_errors[experiment])
                    results[experiment][method] = evaluate_experiment(
                        script, experiment, instances[experiment], tmp_root / method / experiment,
                        None if args.dump is None else args.dump / method,
                    )
                    del failures[method][experiment]
                except PredictorFailure as exc:
                    failures[method][experiment] = str(exc)
                except Exception as exc:  # anything else the method triggers is a failure too
                    failures[method][experiment] = f"{type(exc).__name__}: {exc}"
                    traceback.print_exc()
                status = failures[method].get(experiment)
                print(f"[{SLICE}] {experiment} / {method}: {'FAILED: ' + status if status else 'ok'}", flush=True)
            shutil.rmtree(tmp_root / method, ignore_errors=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
        failures = {m: f for m, f in failures.items() if f}
        scores = write_scores(out, results, failures)
    print(json.dumps(scores, indent=2, sort_keys=True))
    if not scripts:
        raise SystemExit("no predictors found under predictors/")


if __name__ == "__main__":
    main()
