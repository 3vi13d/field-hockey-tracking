"""v6.16d identity stage: apply the v6.16b piece gate using clusters saved by the offline pass.
Usage: lookup_gate.py BANDS_NPZ MODEL_JSON DRAWN_IN OUT_PKL REPORT_JSON [--run-dir DIR]
No clustering and no sklearn at runtime. Piece decision: confirmed team A only when the piece-median shirt
evidence is A and the piece-median sock evidence is A (same missing-evidence rule as v6.16b)."""
import sys as _wg_sys, os as _wg_os
_wg_here = _wg_os.path.dirname(_wg_os.path.abspath(__file__))
for _wg_p in (_wg_here, _wg_os.path.dirname(_wg_here)):
    if _wg_p not in _wg_sys.path:
        _wg_sys.path.insert(0, _wg_p)
import safe_output as wg
wg.begin_run(_wg_os.path.abspath(_wg_os.path.join(_wg_os.path.dirname(_wg_os.path.abspath(__file__)), '..')), 'v6_16d_offline_gate')
import sys, json, pickle, numpy as np
from collections import defaultdict, Counter

BANDS, MODEL, DIN, DOUT, REP = sys.argv[1:6]
R = np.load(BANDS)['rows']
fi_a = R[:, 0].astype(int); tid_a = R[:, 1].astype(int)
UP = R[:, 4:7]; SOCK = R[:, 10:13]
m = json.load(open(MODEL))

def nanmed(X, axis=0):
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    out = np.empty(X.shape[1])
    for c in range(X.shape[1]):
        col = X[:, c]
        col = col[~np.isnan(col)]
        n = col.size
        if n == 0:
            out[c] = np.nan; continue
        col = np.sort(col)
        out[c] = col[n // 2] if n % 2 else 0.5 * (col[n // 2 - 1] + col[n // 2])
    return out

def labels_for(X, part):
    X = np.asarray(X, float)
    mu = np.asarray(part['mu']); sd = np.asarray(part['sd']); C = np.asarray(part['centres'])
    team_c = np.array(part['team'])
    ok = ~np.isnan(X).any(axis=1)
    out = np.full(len(X), None, dtype=object)
    if ok.any():
        Z = (X[ok] - mu) / sd
        d = ((Z[:, None, :] - C[None]) ** 2).sum(2)
        out[ok] = team_c[d.argmin(1)]
    return out

D = pickle.load(open(DIN, 'rb'))
drawn = dict(D['drawn'])
piece_of = D['piece_of']
piece_rows = defaultdict(list)
for i in range(len(R)):
    p = piece_of.get((int(tid_a[i]), int(fi_a[i])))
    if p is not None:
        piece_rows[p].append(i)
pids = list(piece_rows)
PU = np.array([nanmed(UP[piece_rows[p]], 0) for p in pids], float).reshape(-1, 3)
PS = np.array([nanmed(SOCK[piece_rows[p]], 0) for p in pids], float).reshape(-1, 3)
pl_u = labels_for(PU, m['shirt'])
pl_s = labels_for(PS, m['sock'])
piece_dec = {p: (pl_u[k], pl_s[k]) for k, p in enumerate(pids)}

def confirmed(sh, so):
    if sh is None and so is None:
        return True
    if sh is None:
        return so == 'A'
    if so is None:
        return sh == 'A'
    return sh == 'A' and so == 'A'

new = dict(drawn)
dropped = 0
stats = Counter()
for (fi, tid), v in drawn.items():
    if v is None:
        continue
    sh, so = piece_dec.get(piece_of.get((tid, fi)), (None, None))
    ok = confirmed(sh, so)
    stats[(sh, so, ok)] += 1
    if not ok:
        new[(fi, tid)] = None
        dropped += 1
out = dict(D)
out['drawn'] = new
wg.dump_pickle(out, wg.out_path(DOUT))
rep = dict(mode='piece', named_before=sum(1 for v in drawn.values() if v is not None), dropped=dropped,
           decision_counts={str(k): v for k, v in stats.items()})
wg.dump_json(rep, wg.out_path(REP), indent=1)
print(json.dumps(rep))
