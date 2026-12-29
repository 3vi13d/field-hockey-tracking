"""Fast form of the v6.16d kit lookup decisions used by the offline lost-name lookup.

Matches band rows to pieces with a sorted integer index instead of one dictionary
lookup per row, and returns the same blocked boxes as src/lookup_gate.py.
"""
import json
import pickle
from collections import defaultdict

import numpy as np


def kit_blocked(D, bands, model, kit_drawn):
    """Boxes of pieces whose v6.16d shirt and sock decision rejected team A."""
    with np.load(bands) as z:
        R = z["rows"]
    fi_a = R[:, 0].astype(int)
    tid_a = R[:, 1].astype(int)
    UP = R[:, 4:7]
    SOCK = R[:, 10:13]
    with open(model) as f:
        m = json.load(f)
    with open(kit_drawn, "rb") as f:
        gate_D = pickle.load(f)
    piece_of = gate_D["piece_of"]
    items = list(piece_of.items())
    if items:
        kt = np.fromiter((k[0] for k, _ in items), np.int64, len(items))
        kf = np.fromiter((k[1] for k, _ in items), np.int64, len(items))
        kp = np.fromiter((v for _, v in items), np.int64, len(items))
        span = int(max(int(kf.max()), int(fi_a.max()) if len(fi_a) else 0)) + 1
        enc_p = kt * span + kf
        enc_r = tid_a.astype(np.int64) * span + fi_a.astype(np.int64)
        order = np.argsort(enc_p, kind="mergesort")
        enc_s = enc_p[order]
        kp_s = kp[order]
        idx = np.searchsorted(enc_s, enc_r)
        idx_clip = np.minimum(idx, len(enc_s) - 1)
        hit = (idx < len(enc_s)) & (enc_s[idx_clip] == enc_r)
        rows = np.nonzero(hit)[0]
        pids_r = kp_s[idx_clip[hit]]
    else:
        rows = np.empty(0, np.int64)
        pids_r = np.empty(0, np.int64)
    piece_rows = defaultdict(list)
    for r, p in zip(rows.tolist(), pids_r.tolist()):
        piece_rows[p].append(r)
    # Keep the original piece order: first appearance of each piece while scanning rows.
    pids = list(piece_rows)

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

    def labels_for(X, part):
        X = np.asarray(X, float)
        mu = np.asarray(part["mu"])
        sd = np.asarray(part["sd"])
        C = np.asarray(part["centres"])
        team_c = np.array(part["team"])
        ok = ~np.isnan(X).any(axis=1)
        out = np.full(len(X), None, dtype=object)
        if ok.any():
            Z = (X[ok] - mu) / sd
            d = ((Z[:, None, :] - C[None]) ** 2).sum(2)
            out[ok] = team_c[d.argmin(1)]
        return out

    def confirmed(sh, so):
        if sh is None and so is None:
            return True
        if sh is None:
            return so == "A"
        if so is None:
            return sh == "A"
        return sh == "A" and so == "A"

    PU = np.array([nanmed(UP[piece_rows[p]]) for p in pids], float).reshape(-1, 3)
    PS = np.array([nanmed(SOCK[piece_rows[p]]) for p in pids], float).reshape(-1, 3)
    pl_u = labels_for(PU, m["shirt"])
    pl_s = labels_for(PS, m["sock"])
    piece_dec = {p: (pl_u[k], pl_s[k]) for k, p in enumerate(pids)}
    out = set()
    for i, dec in piece_dec.items():
        if not confirmed(*dec):
            piece = D["pieces"][i]
            out.update((f, piece["tid"]) for f in piece["frames"])
    return out
