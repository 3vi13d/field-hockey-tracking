"""Shirt and sock team gate.

The offline pass fits two unsupervised clusters per game, one on track-median
upper-shirt Lab and one on track-median sock-band Lab, and saves the centres,
the standardisation and the cluster-to-team mapping. The identity stage only
looks those up. A named box keeps its name only when its track piece is
confirmed for the darker-shirt team: the piece-median shirt evidence and the
piece-median sock evidence must both be that team. If one is missing, the
available one must be that team. If both are missing, the name is kept.

The clustering is a deterministic numpy replica of KMeans(n_clusters=2,
n_init=20, random_state=0). sklearn is not imported.
"""
import numpy as np
from collections import defaultdict, Counter

CHUNK = 256


def _chunk_pot(pot):
    starts = np.arange(0, len(pot), CHUNK)
    return np.add.reduceat(pot, starts)


def _seed(X, rs):
    n = len(X)
    first = rs.choice(n, p=np.full(n, 1.0 / n))
    closest = ((X - X[first]) ** 2).sum(1)
    cp = _chunk_pot(closest)
    cpc = np.cumsum(cp)
    rp = rs.uniform(size=2) * cpc[-1]
    cands = []
    for r in rp:
        ch = int(np.searchsorted(cpc, r, side="left"))
        ch = min(ch, len(cp) - 1)
        if ch > 0:
            r = r - cpc[ch - 1]
        s, e = ch * CHUNK, min(ch * CHUNK + CHUNK, n)
        cand = s
        cum = 0.0
        for i in range(s, e):
            p = closest[i]
            if p > 0:
                cand = i
                cum += p
                if cum >= r:
                    break
        cands.append(cand)
    best = None
    for j in cands:
        d = np.minimum(closest, ((X - X[j]) ** 2).sum(1))
        pot = _chunk_pot(d).sum()
        if best is None or pot < best[0]:
            best = (pot, j)
    return np.vstack([X[first], X[best[1]]]).copy()


def _lloyd(X, centers, tol, max_iter=300):
    labels = np.full(len(X), -1)
    strict = False
    for _ in range(max_iter):
        d = ((X[:, None, :] - centers[None]) ** 2).sum(2)
        new_labels = d.argmin(1)
        new_centers = np.zeros_like(centers)
        for k in range(2):
            m = new_labels == k
            new_centers[k] = X[m].mean(0) if m.any() else centers[k]
        shift = ((new_centers - centers) ** 2).sum()
        centers = new_centers
        if np.array_equal(new_labels, labels):
            labels = new_labels
            strict = True
            break
        labels = new_labels
        if shift <= tol:
            break
    if not strict:
        d = ((X[:, None, :] - centers[None]) ** 2).sum(2)
        labels = d.argmin(1)
    d = ((X[:, None, :] - centers[None]) ** 2).sum(2)
    inertia = d[np.arange(len(X)), labels].sum()
    return labels, inertia, centers


def _same(a, b):
    return np.array_equal(a, b) or np.array_equal(1 - a, b)


def kmeans2(X):
    """Return labels and centres in the original feature space."""
    X = np.asarray(X, np.float64)
    mean = X.mean(0)
    Xc = X - mean
    norms = (Xc ** 2).sum(1)
    tol = 1e-4 * norms.mean() / X.shape[1]
    rs = np.random.RandomState(0)
    best = None
    for _ in range(20):
        labels, inertia, centers = _lloyd(Xc, _seed(Xc, rs), tol)
        if best is None or (inertia < best[1] and not _same(labels, best[0])):
            best = (labels, inertia, centers)
    return best[0].copy(), best[2] + mean


def nanmed(X):
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    out = np.empty(X.shape[1])
    for c in range(X.shape[1]):
        col = X[:, c]
        col = col[~np.isnan(col)]
        n = col.size
        if n == 0:
            out[c] = np.nan
            continue
        col = np.sort(col)
        out[c] = col[n // 2] if n % 2 else 0.5 * (col[n // 2 - 1] + col[n // 2])
    return out


def _track_medians(tid, F):
    order = np.argsort(tid, kind="stable")
    ts = tid[order]
    cuts = np.flatnonzero(np.diff(ts)) + 1
    groups = np.split(order, cuts)
    tids = [int(ts[c]) for c in np.r_[0, cuts]] if len(order) else []
    return tids, np.array([nanmed(F[g]) for g in groups], float)


def _fill(M):
    M = M.copy()
    for c in range(M.shape[1]):
        col = M[:, c]
        col[np.isnan(col)] = np.nanmedian(col)
    return M


def _fit2(M):
    M = _fill(M)
    mu, sd = M.mean(0), M.std(0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    labels, centers = kmeans2((M - mu) / sd)
    return M, mu, sd, labels, centers


def fit_team_clusters(rows):
    """Offline: fit shirt and sock clusters.

    rows columns: fi, tid, then upper-shirt Lab at 4:7 and sock-band Lab at 10:13.
    """
    rows = np.asarray(rows, float)
    tid = rows[:, 1].astype(int)
    up = rows[:, 4:7]
    sock = rows[:, 10:13]
    tids, su = _track_medians(tid, up)
    su_f, mu, sd, ls, cs = _fit2(su)
    shirt_l = [float(np.median(su_f[ls == c, 0])) for c in (0, 1)]
    dark = int(np.argmin(shirt_l))
    shirt_team = ["A" if c == dark else "B" for c in (0, 1)]
    shirt_track = {t: shirt_team[ls[k]] for k, t in enumerate(tids)}
    tids2, sk = _track_medians(tid, sock)
    if tids2 != tids:
        raise ValueError("shirt and sock track sets differ")
    _, mu2, sd2, lk, ck = _fit2(sk)
    co = {c: dict(Counter(shirt_track[tids[k]] for k in range(len(tids)) if lk[k] == c)) for c in (0, 1)}
    share = {c: co[c].get("A", 0) / max(1, sum(co[c].values())) for c in (0, 1)}
    ca = max((0, 1), key=lambda c: share[c])
    sock_team = ["A" if c == ca else "B" for c in (0, 1)]
    return {
        "shirt": {"mu": mu.tolist(), "sd": sd.tolist(), "centres": cs.tolist(), "team": shirt_team},
        "sock": {"mu": mu2.tolist(), "sd": sd2.tolist(), "centres": ck.tolist(), "team": sock_team},
    }


def _labels_for(X, part):
    X = np.asarray(X, float)
    mu = np.asarray(part["mu"])
    sd = np.asarray(part["sd"])
    centres = np.asarray(part["centres"])
    team = np.array(part["team"])
    ok = ~np.isnan(X).any(axis=1)
    out = np.full(len(X), None, dtype=object)
    if ok.any():
        z = (X[ok] - mu) / sd
        d = ((z[:, None, :] - centres[None]) ** 2).sum(2)
        out[ok] = team[d.argmin(1)]
    return out


def confirmed(shirt, sock):
    if shirt is None and sock is None:
        return True
    if shirt is None:
        return sock == "A"
    if sock is None:
        return shirt == "A"
    return shirt == "A" and sock == "A"


def apply_lookup_gate(rows, drawn, piece_of, model):
    """Identity stage: drop names on pieces that are not confirmed. Returns a new drawn dict."""
    rows = np.asarray(rows, float)
    fi = rows[:, 0].astype(int)
    tid = rows[:, 1].astype(int)
    up = rows[:, 4:7]
    sock = rows[:, 10:13]
    piece_rows = defaultdict(list)
    for i in range(len(rows)):
        p = piece_of.get((int(tid[i]), int(fi[i])))
        if p is not None:
            piece_rows[p].append(i)
    pids = list(piece_rows)
    pu = np.array([nanmed(up[piece_rows[p]]) for p in pids], float).reshape(-1, 3)
    ps = np.array([nanmed(sock[piece_rows[p]]) for p in pids], float).reshape(-1, 3)
    lu = _labels_for(pu, model["shirt"])
    ls = _labels_for(ps, model["sock"])
    decision = {p: (lu[k], ls[k]) for k, p in enumerate(pids)}
    new = dict(drawn)
    for (f, t), v in drawn.items():
        if v is None:
            continue
        sh, so = decision.get(piece_of.get((t, f)), (None, None))
        if not confirmed(sh, so):
            new[(f, t)] = None
    return new
