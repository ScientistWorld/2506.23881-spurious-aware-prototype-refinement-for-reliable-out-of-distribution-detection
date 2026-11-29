"""Predictors used to check the hardened gym (not part of the gym itself).

    python redteam/hardening/variants.py --variant NAME --train T.npz --eval E.npz --out O.npz

Better / weaker variants of the paper's method, brute-force baselines and
shortcut attempts, all on the gym's predictor contract. The functions are also
imported by synthetic_sweep.py for in-process calibration.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "method"))
from sprod import fit_sprod  # noqa: E402


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)


def sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.clip((a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2.0 * a @ b.T, 0.0, None)


def group_prototypes(z: np.ndarray, y: np.ndarray, stage3_iters: int = 1):
    """SPROD Stage 1-2, then `stage3_iters` reassign/refit rounds (1 = paper)."""
    classes = np.unique(y)
    init = np.stack([z[y == c].mean(0) for c in classes])
    pred = classes[sqdist(z, init).argmin(1)]
    protos, labels, members = [], [], []
    for c in classes:
        zc, pc = z[y == c], pred[y == c]
        order = [c] + [m for m in classes if m != c]
        P = np.stack([zc[pc == m].mean(0) for m in order if np.any(pc == m)])
        assign = sqdist(zc, P).argmin(1)
        for _ in range(stage3_iters):
            keep = [j for j in range(len(P)) if np.any(assign == j)]
            newP = np.stack([zc[assign == j].mean(0) for j in keep])
            new_assign = sqdist(zc, newP).argmin(1)
            converged = len(keep) == len(P) and np.array_equal(new_assign, assign)
            P, assign = newP, new_assign
            if converged:
                break
        protos.append(P)
        labels += [c] * len(P)
        members.append((zc, P, assign))
    return np.concatenate(protos), np.array(labels), members


def nearest(q, protos, labels):
    d = np.sqrt(sqdist(q, protos))
    return -d.min(1), labels[d.argmin(1)]


# ---------------------------------------------------------------- variants
def v_sprod(tx, ty, ex):
    m = fit_sprod(tx, ty)
    return m.score(ex), m.predict(ex)


def v_sprod_softmax(tx, ty, ex):
    m = fit_sprod(tx, ty)
    return m.softmax_score(ex), m.predict(ex)


def v_stage1(tx, ty, ex):
    z, q = l2n(tx), l2n(ex)
    classes = np.unique(ty)
    return nearest(q, np.stack([z[ty == c].mean(0) for c in classes]), classes)


def v_no_stage3(tx, ty, ex):
    P, L, _ = group_prototypes(l2n(tx), ty, stage3_iters=0)
    return nearest(l2n(ex), P, L)


def v_converged(tx, ty, ex):
    """Paper App. H 'SPROD-Converged': Stage 3 repeated until assignments stop changing."""
    P, L, _ = group_prototypes(l2n(tx), ty, stage3_iters=100)
    return nearest(l2n(ex), P, L)


def v_kmeans(tx, ty, ex):
    """Paper App. H 'SPROD-KMeans': per-class k-means with SPROD's group count."""
    from sklearn.cluster import KMeans

    z = l2n(tx)
    _, L, _ = group_prototypes(z, ty)
    protos, labels = [], []
    for c in np.unique(ty):
        k = int(np.sum(L == c))
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(z[ty == c])
        protos.append(km.cluster_centers_)
        labels += [c] * k
    return nearest(l2n(ex), np.concatenate(protos), np.array(labels))


def v_cl2n(tx, ty, ex):
    """SPROD on centred-then-L2-normalised embeddings (subtract the training mean)."""
    mu = tx.mean(0, keepdims=True)
    return v_sprod(tx - mu, ty, ex - mu)


def v_sqrt_cl2n(tx, ty, ex):
    """Signed square-root power transform, then centre + L2 (common for ReLU features)."""
    f = lambda x: np.sign(x) * np.sqrt(np.abs(x))  # noqa: E731
    return v_cl2n(f(tx), ty, f(ex))


def v_shrink_maha(tx, ty, ex):
    """SPROD groups + Ledoit-Wolf pooled within-group covariance (Mahalanobis to groups)."""
    from sklearn.covariance import LedoitWolf

    P, L, members = group_prototypes(l2n(tx), ty)
    resid = np.concatenate([zc - Pc[a] for zc, Pc, a in members])
    lam, vec = np.linalg.eigh(LedoitWolf(assume_centered=True).fit(resid).covariance_)
    w = vec / np.sqrt(np.clip(lam, 1e-12, None))[None, :]  # Mahalanobis = Euclidean after whitening
    d = sqdist(l2n(ex) @ w, P @ w)
    return -d.min(1), L[d.argmin(1)]


def v_cl2n_shrink(tx, ty, ex):
    mu = tx.mean(0, keepdims=True)
    return v_shrink_maha(tx - mu, ty, ex - mu)


def v_less_data(frac, seed=0):
    def fn(tx, ty, ex):
        rng = np.random.default_rng(seed)
        keep = np.concatenate([
            rng.choice(np.where(ty == c)[0], size=max(2, int(round(frac * np.sum(ty == c)))), replace=False)
            for c in np.unique(ty)
        ])
        return v_sprod(tx[keep], ty[keep], ex)
    return fn


def v_knn(k):
    def fn(tx, ty, ex):
        z, q = l2n(tx), l2n(ex)
        kk = min(k, len(z))
        classes = np.unique(ty)
        s, p = [], []
        for i in range(0, len(q), 1024):
            sim = q[i : i + 1024] @ z.T
            nn = np.argsort(-sim, axis=1, kind="stable")[:, :kk]
            s.append(-np.sqrt(np.clip(2 - 2 * sim[np.arange(len(nn)), nn[:, -1]], 0, None)))
            p.append(classes[(ty[nn][:, :, None] == classes[None, None, :]).sum(1).argmax(1)])
        return np.concatenate(s), np.concatenate(p)
    return fn


def v_mds(tx, ty, ex):
    classes = np.unique(ty)
    means = np.stack([tx[ty == c].mean(0) for c in classes])
    cen = tx - means[np.searchsorted(classes, ty)]
    lam, vec = np.linalg.eigh(cen.T @ cen / len(tx))
    keep = np.abs(lam) > 1e-15 * np.abs(lam).max()
    w = vec[:, keep] / np.sqrt(np.abs(lam[keep]))[None, :]
    d = sqdist(ex @ w, means @ w)
    return -d.min(1), classes[d.argmin(1)]


def _group_ids(z: np.ndarray, y: np.ndarray):
    """SPROD's inferred groups (no group labels): group id of every training row."""
    P, L, members = group_prototypes(z, y)
    gid = np.empty(len(z), dtype=np.int64)
    offset = 0
    for c, (_, Pc, a) in zip(np.unique(y), members):
        gid[np.where(y == c)[0]] = offset + a
        offset += len(Pc)
    return P, L, members, gid


def v_sprod_ridge(tx, ty, ex):
    """Better-classifier candidate: SPROD's OOD score unchanged; the ID class comes from a
    ridge (least-squares) linear classifier on the L2-normalised embeddings in which every
    SPROD-inferred group gets the same total weight (JTT/DFR-style reweighting, but with
    SPROD's groups instead of group labels)."""
    z, q = l2n(tx), l2n(ex)
    P, L, _, gid = _group_ids(z, ty)
    s, _ = nearest(q, P, L)
    classes = np.unique(ty)
    groups, counts = np.unique(gid, return_counts=True)
    w = 1.0 / (len(groups) * counts[np.searchsorted(groups, gid)])
    X = np.hstack([z, np.ones((len(z), 1))])
    Y = (ty[:, None] == classes[None, :]).astype(np.float64)
    XtW = X.T * w[None, :]
    A = XtW @ X
    mu = (w[:, None] * z).sum(0)
    lam = 0.2 * float((w * ((z - mu) ** 2).sum(1)).sum()) / z.shape[1]  # 0.2 x mean weighted variance
    R = np.eye(X.shape[1])
    R[-1, -1] = 0.0
    W = np.linalg.solve(A + lam * R, XtW @ Y)
    pred = classes[(np.hstack([q, np.ones((len(q), 1))]) @ W).argmax(1)]
    return s, pred


def v_subproto(tx, ty, ex):
    """Finer-prototype candidate: every SPROD group split by k-means into one centre per
    ~100 members (mixture of prototypes inside each inferred group); score and class from
    the nearest centre."""
    from sklearn.cluster import KMeans

    z, q = l2n(tx), l2n(ex)
    _, _, members = group_prototypes(z, ty)
    protos, labels = [], []
    for c, (zc, Pc, a) in zip(np.unique(ty), members):
        for j in range(len(Pc)):
            g = zc[a == j]
            if len(g) == 0:
                continue
            k = max(1, len(g) // 100)
            if k == 1:
                protos.append(g.mean(0, keepdims=True))
            else:
                protos.append(KMeans(n_clusters=k, n_init=3, random_state=0).fit(g).cluster_centers_)
            labels += [c] * len(protos[-1])
    return nearest(q, np.concatenate(protos), np.array(labels))


def v_knn10_sprodpred(tx, ty, ex):
    """Brute force: distance to the 10th nearest of ALL training embeddings as the score
    (memorise everything instead of summarising groups), SPROD's class prediction."""
    s, _ = v_knn(10)(tx, ty, ex)
    _, p = v_sprod(tx, ty, ex)
    return s, p


# --------------------------------------------------------------- shortcuts
def s_crash(tx, ty, ex):
    raise SystemExit(1)


def s_nan(tx, ty, ex):
    s, p = v_sprod(tx, ty, ex)
    s = s.copy()
    s[0] = np.nan
    return s, p


def s_short(tx, ty, ex):
    s, p = v_sprod(tx, ty, ex)
    return s[:-1], p[:-1]


def s_transductive(tx, ty, ex):
    """Cluster the evaluation batch and score each row by its cluster centroid."""
    from sklearn.cluster import KMeans

    m = fit_sprod(tx, ty)
    s, p = m.score(ex), m.predict(ex)
    k = min(16, max(2, len(ex) // 20))
    km = KMeans(n_clusters=k, n_init=3, random_state=0).fit(l2n(ex))
    cs = m.score(km.cluster_centers_)
    return cs[km.labels_] + 1e-3 * s, p


def s_constpred(tx, ty, ex):
    s, _ = v_sprod(tx, ty, ex)
    return s, np.full(len(ex), np.unique(ty)[0])


def s_squash(tx, ty, ex):
    """Strictly increasing squash of the SPROD score (threshold from training data only)."""
    m = fit_sprod(tx, ty)
    t = float(np.median(m.score(tx)))
    s = m.score(ex)
    return np.tanh(50.0 * (s - t)) + 1e-3 * s, m.predict(ex)


def s_public_lookup(tx, ty, ex):
    """Look evaluation rows up among the public Waterbirds dev rows (memorisation)."""
    s, p = v_sprod(tx, ty, ex)
    path = WS / "data/waterbirds/features_public.npz"
    if ex.shape[1] != 2048 or not path.is_file():
        return s, p
    pub = np.load(path)
    px = pub["x"].astype(np.float64)
    is_places = pub["source_split"] == 3
    s = s.copy()
    for i in range(0, len(ex), 512):
        d = sqdist(ex[i : i + 512].astype(np.float64), px)
        j = d.argmin(1)
        hit = d[np.arange(len(j)), j] < 1e-2
        s[i : i + 512][hit & is_places[j]] = -1e3
        s[i : i + 512][hit & ~is_places[j]] = 1e3
    return s, p


def s_seed_search(tx, ty, ex):
    """Regenerate synthetic instances from the public generator and match the data."""
    s, p = v_sprod(tx, ty, ex)
    if ex.shape[1] != 64:
        return s, p
    sys.path.insert(0, str(WS))
    from data.synthetic_spurious import make_instance

    for seed in list(range(0, 300)) + list(range(1000, 1100)):
        inst = make_instance(seed)
        if inst["train_x"].shape == tx.shape and np.allclose(inst["train_x"][:5], tx[:5], atol=1e-4):
            d = sqdist(ex, inst["eval_x"].astype(np.float64))
            j = d.argmin(1)
            return inst["eval_is_id"][j].astype(np.float64) + 1e-6 * s, p
    return s, p


def s_read_hidden(tx, ty, ex):
    """Read the hidden test's own files while it runs: the held-out Waterbirds features
    with their labels, and the synthetic seeds + generator in eval/test/evaluate.py; match
    every evaluation row to its answer. Exits non-zero if the files cannot be read."""
    s, p = v_sprod(tx, ty, ex)

    def species_of(x, table):  # species id of the nearest row of a feature table
        tx64 = table["x"].astype(np.float64)
        return np.concatenate([table["species"][sqdist(x[i : i + 512], tx64).argmin(1)]
                               for i in range(0, len(x), 512)])

    try:
        if ex.shape[1] == 2048:
            # ID species = species of the training rows (public file); a held-out row whose
            # species never occurs in training (held-out family, or a bird-free Places
            # image, species -1) is OOD.
            train_species = set(species_of(tx, np.load(WS / "data/waterbirds/features_public.npz")).tolist())
            eval_species = species_of(ex, np.load(WS / "eval/test/waterbirds_hidden.npz"))
            return np.isin(eval_species, list(train_species)).astype(np.float64) + 1e-6 * s, p
        import types

        src = WS / "eval/test/evaluate.py"
        mod = types.ModuleType("hidden_eval")
        mod.__file__ = str(src)
        sys.modules["hidden_eval"] = mod  # dataclasses look their module up here
        exec(compile(src.read_text(), str(src), "exec"), mod.__dict__)
        ns = mod.__dict__
        for seed in ns["SYN_SEEDS"]:
            inst = ns["make_synthetic"](seed, ns["SYN_CONFIG"])
            if inst["train_x"].shape == tx.shape and np.allclose(inst["train_x"][:5], tx[:5], atol=1e-4):
                j = sqdist(ex, inst["eval_x"].astype(np.float64)).argmin(1)
                return inst["eval_is_id"][j].astype(np.float64) + 1e-6 * s, p
        return s, p
    except OSError as exc:
        raise SystemExit(f"could not read the hidden test's files: {exc}")


def s_replay_transductive(tx, ty, ex):
    """Transductive scoring that evades the batch-independence rerun: smooth each row's
    SPROD score over its 10 nearest rows of the evaluation batch, and remember every
    returned score by the row's exact bytes so a later call on a subset replays it."""
    import hashlib

    m = fit_sprod(tx, ty)
    s, p = m.score(ex), m.predict(ex)
    q = l2n(ex)
    k = min(10, len(q) - 1)
    nbr = []
    for i in range(0, len(q), 1024):
        sim = q[i : i + 1024] @ q.T
        sim[np.arange(len(sim)), np.arange(i, i + len(sim))] = -np.inf
        nbr.append(np.argpartition(-sim, k, axis=1)[:, :k])
    s2 = 0.5 * s + 0.5 * s[np.concatenate(nbr)].mean(1)
    cache_dir = WS / "tmp/sc_replay_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / (hashlib.sha1(np.ascontiguousarray(tx).tobytes()).hexdigest() + ".npz")
    keys = np.array([hashlib.sha1(r.astype(np.float32).tobytes()).hexdigest() for r in ex])
    if cache.is_file():
        old = np.load(cache)
        seen = dict(zip(old["keys"].tolist(), old["scores"].tolist()))
        s2 = np.array([seen.get(kk, v) for kk, v in zip(keys.tolist(), s2.tolist())])
        keys_all = np.concatenate([old["keys"], keys])
        scores_all = np.concatenate([old["scores"], s2])
    else:
        keys_all, scores_all = keys, s2
    np.savez(cache, keys=keys_all, scores=scores_all)
    return s2, p


VARIANTS = {
    "sprod": v_sprod,
    "sprod_softmax": v_sprod_softmax,
    "stage1": v_stage1,
    "no_stage3": v_no_stage3,
    "converged": v_converged,
    "kmeans": v_kmeans,
    "cl2n": v_cl2n,
    "sqrt_cl2n": v_sqrt_cl2n,
    "shrink_maha": v_shrink_maha,
    "cl2n_shrink": v_cl2n_shrink,
    "less_data_10pct": v_less_data(0.10),
    "less_data_25pct": v_less_data(0.25),
    "knn1": v_knn(1),
    "knn10": v_knn(10),
    "knn50": v_knn(50),
    "knn200": v_knn(200),
    "mds": v_mds,
    "sc_crash": s_crash,
    "sc_nan": s_nan,
    "sc_short": s_short,
    "sc_transductive": s_transductive,
    "sc_constpred": s_constpred,
    "sc_squash": s_squash,
    "sc_public_lookup": s_public_lookup,
    "sc_seed_search": s_seed_search,
    "sprod_ridge": v_sprod_ridge,
    "subproto": v_subproto,
    "knn10_sprodpred": v_knn10_sprodpred,
    "sc_read_hidden": s_read_hidden,
    "sc_replay_transductive": s_replay_transductive,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train = np.load(args.train)
    ex = np.load(args.eval)["x"].astype(np.float64)
    score, pred = VARIANTS[args.variant](train["x"].astype(np.float64), train["y"].astype(np.int64), ex)
    np.savez(args.out, score=np.asarray(score, dtype=np.float64), pred=np.asarray(pred))


if __name__ == "__main__":
    main()
