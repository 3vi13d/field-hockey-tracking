"""Offline ball-plausibility layer.

Picks one ball path for the whole clip from every candidate (the current drawn ball plus the
detector's low-confidence candidates) with a Viterbi search that also has a "no ball" state.
Each candidate is scored by detector confidence, a static-distractor memory learned from this
game, a player-attention prior (nearest player, players nearby, players moving toward the spot)
and a possession bonus inside stick reach. Moves between candidates are capped by ball speed,
also across short gaps. Frames where nothing is convincing are left without a ball.
"""
import math

import numpy as np

import ball_round_trip as brt

STICK_YD = 2.0
FAR_YD = 6.0
STATIC_RADIUS_YD = 1.0
STATIC_MIN_HITS_S = 2.0
STATIC_SPAN_S = 8.0
STATIC_MAX_ATTENDED = 0.25
MAX_SPEED = 40.0
SWITCH = 2.5
CARRY = 10
FILL_GAP = 12
MAX_CANDS = 4


def project_many(H, fi, xy):
    q = np.einsum('nij,nj->ni', H[fi], np.c_[xy, np.ones(len(xy))])
    w = np.where(np.abs(q[:, 2]) < 1e-9, np.nan, q[:, 2])
    return q[:, :2] / w[:, None]


def player_table(tracks, H, valid, want=None):
    # One flat list of numbers converts to an array faster than a list of per-player tuples.
    rows = []
    ap = rows.append
    nh = len(H)
    vl = np.asarray(valid, bool).tolist()
    wl = None if want is None else np.asarray(want, bool).tolist()
    for f in tracks['frames']:
        i = f['win_frame']
        if i >= nh or not vl[i] or (wl is not None and not wl[i]):
            continue
        for t in f['tracks']:
            tm = t.get('team')
            if t.get('conf', 1.0) < 0.30 or (tm != 'A' and tm != 'B' and tm != 'gk'):
                continue
            bb = t['bbox']
            ap(i)
            ap(t['track_id'])
            ap((bb[0] + bb[2]) * 0.5)
            ap(bb[3])
            ap(tm == 'A')
    R = np.array(rows, float).reshape(-1, 5)
    fi = R[:, 0].astype(int)
    P = project_many(H, fi, R[:, 2:4])
    order = np.lexsort((fi, R[:, 1]))
    tid = R[order, 1]
    key = tid * 1e6 + fi[order]
    prev = np.searchsorted(key, key - 9)
    a, b = order[prev], order
    gap = fi[b] - fi[a]
    ok = (R[a, 1] == R[b, 1]) & (gap >= 5) & (gap <= 20)
    a, b, gap = a[ok], b[ok], gap[ok]
    v = (P[b] - P[a]) / (gap[:, None] / 29.97)
    V = np.zeros_like(P)
    V[a] = v
    V[b] = v
    srt = np.argsort(fi, kind='stable')
    fi = fi[srt]
    return dict(P=P[srt], V=V[srt], A=R[srt, 4] > 0, idx=np.searchsorted(fi, np.arange(len(H) + 1)))


def attention(pt, fi, C):
    """For each candidate: nearest player distance, players within 8 yd, fastest closing speed."""
    idx = pt['idx']
    cnt = idx[fi + 1] - idx[fi]
    m = int(cnt.max()) if len(cnt) else 0
    if m == 0:
        z = np.zeros(len(C))
        return np.full(len(C), 30.0), z, z
    col = np.arange(m)
    mask = col[None] < cnt[:, None]
    j = np.minimum(idx[fi][:, None] + col[None], len(pt['P']) - 1)
    # Same arithmetic as the 2-column form, done per coordinate with np.take, which is faster.
    PP = pt['P']
    dx = C[:, 0, None] - np.take(PP[:, 0], j)
    dy = C[:, 1, None] - np.take(PP[:, 1], j)
    d = np.where(mask, np.hypot(dx, dy), np.inf)
    near = np.minimum(d.min(1), 30.0)
    close_by = d < 8
    A = np.take(pt['A'], j)
    crowd = close_by.sum(1) + ((close_by & A).any(1) & (close_by & ~A).any(1))
    VV = pt['V']
    cl = (dx * np.take(VV[:, 0], j) + dy * np.take(VV[:, 1], j)) / np.maximum(d, 1e-6)
    close = np.where(d < 15, cl, 0).max(1)
    return near, crowd.astype(float), close


def gather(ball, low, H, valid):
    fi, xy, conf, drawn = [], [], [], []
    for i, f in enumerate(ball['frames']):
        if not valid[i]:
            continue
        b = f.get('ball')
        if b:
            fi.append(i); xy.append(b); conf.append(max(float(f.get('conf') or 0), 0.25)); drawn.append(1)
        if low is None:
            continue
        cs = low[i]['cands']
        if len(cs) > MAX_CANDS:
            cs = sorted(cs, key=lambda c: -c[2])[:MAX_CANDS]
        for x, y, c in cs:
            if b and abs(x - b[0]) < 12 and abs(y - b[1]) < 12:
                continue
            fi.append(i); xy.append((x, y)); conf.append(c); drawn.append(0)
    fi = np.array(fi, int)
    xy = np.array(xy, float).reshape(-1, 2)
    P = project_many(H, fi, xy)
    ok = np.isfinite(P).all(1)
    return fi[ok], P[ok], xy[ok], np.array(conf)[ok], np.array(drawn, bool)[ok]


def learn_distractors(fi, P, near, fps):
    """Spots where ball-like detections keep sitting still over many seconds, mostly unattended."""
    cell = np.floor(P / 0.5).astype(int)
    key = (cell[:, 0] + 1000) * 4000 + cell[:, 1] + 1000
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    where = {int(k): n for n, k in enumerate(u)}
    order = np.argsort(inv, kind='stable')
    bounds = np.r_[0, np.cumsum(cnt)]
    need = STATIC_MIN_HITS_S * fps
    used = set()
    spots = []
    for n in np.argsort(-cnt):
        if cnt[n] * 9 < need:
            break
        k0 = int(u[n])
        if k0 in used:
            continue
        nb = [k0 + dx * 4000 + dy for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        ids = np.concatenate([order[bounds[where[k]]:bounds[where[k] + 1]] for k in nb if k in where])
        if len(ids) < need:
            continue
        m = np.median(P[ids], 0)
        ids = ids[np.hypot(*(P[ids] - m).T) <= STATIC_RADIUS_YD]
        fr = np.unique(fi[ids])
        if len(fr) < need or fr[-1] - fr[0] < STATIC_SPAN_S * fps:
            continue
        used.update(nb)
        att = float((near[ids] <= STICK_YD).mean())
        if att <= STATIC_MAX_ATTENDED:
            spots.append(dict(pitch=[round(float(m[0]), 2), round(float(m[1]), 2)], frames=int(len(fr)),
                              span_s=round(float(fr[-1] - fr[0]) / fps, 1), attended=round(att, 2)))
    return spots


def emission(P, conf, drawn, near, crowd, close, spots):
    s = 4.0 * (conf - 0.12) + 0.6 * drawn
    s += 0.8 * (near <= STICK_YD)
    far = np.maximum(near - FAR_YD, 0)
    s -= 0.35 * far * np.where(close > 2.0, 0.5, 1.0)
    s += 0.08 * np.minimum(crowd, 6) + 0.2 * (close > 2.0)
    for sp in spots:
        hit = np.hypot(P[:, 0] - sp['pitch'][0], P[:, 1] - sp['pitch'][1]) <= STATIC_RADIUS_YD
        s -= hit * np.where(near <= STICK_YD, 0.5, 3.0)
    return s


def viterbi(n, fi, P, S, fps):
    """States: 0 = no ball, then each candidate of the frame. A no-ball stretch shorter than CARRY
    frames remembers where the ball was, so the speed cap also holds across short gaps."""
    step = MAX_SPEED / fps
    bounds = np.searchsorted(fi, np.arange(n + 1)).tolist()
    X, Y, Sc = P[:, 0].tolist(), P[:, 1].tolist(), S.tolist()
    hyp = math.hypot
    back = [None] * n
    # hidden state carries (last candidate index, frames since)
    prev = [0.0]
    prev_start = 0
    prev_len = 0
    ci, cg = -1, CARRY + 1
    for i in range(n):
        s0 = bounds[i]
        s1 = bounds[i + 1]
        hb, ha = prev[0], 0
        m = 1
        lp = len(prev)
        while m < lp:
            v = prev[m] - SWITCH
            if v > hb:
                hb, ha = v, m
            m += 1
        if ha:
            nci, ncg = prev_start + ha - 1, 1
        else:
            nci, ncg = ci, cg + 1
        cur = [hb]
        bp = [ha]
        p0 = prev[0]
        if prev_len == 0:
            for c in range(s0, s1):
                if ci < 0 or cg > CARRY or hyp(X[c] - X[ci], Y[c] - Y[ci]) <= step * (cg + 1):
                    cur.append(p0 - SWITCH + Sc[c])
                else:
                    cur.append(-1e18 + Sc[c])
                bp.append(0)
        else:
            for c in range(s0, s1):
                x, y = X[c], Y[c]
                best, arg = -1e18, 0
                if ci < 0 or cg > CARRY or hyp(x - X[ci], y - Y[ci]) <= step * (cg + 1):
                    best = p0 - SWITCH
                m = 0
                while m < prev_len:
                    p = prev_start + m
                    d = hyp(x - X[p], y - Y[p])
                    if d <= step:
                        v = prev[m + 1] - 0.6 * d
                        if v > best:
                            best, arg = v, m + 1
                    m += 1
                cur.append(best + Sc[c])
                bp.append(arg)
        back[i] = bp
        prev = cur
        prev_start, prev_len = s0, s1 - s0
        ci, cg = nci, ncg
    s = max(range(len(prev)), key=prev.__getitem__)
    path = np.full(n, -1)
    for i in range(n - 1, -1, -1):
        if s:
            path[i] = bounds[i] + s - 1
        s = back[i][s]
    return path


def _bad_step(H, valid, fps, a, pa, b, pb):
    g = b - a
    if g > 8:
        return False
    dp = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
    if dp <= 90:
        return False
    A, B = brt._project(H, valid, a, *pa), brt._project(H, valid, b, *pb)
    dy = brt._dist(A, B) if A and B else None
    if g <= 4:
        return dp > 180 or (dp > 110 and dp / g > 45) or (dy is not None and dy / (g / fps) > 60)
    return dp > 250 and (dy is None or dy > 8)


def drop_jumps(out, H, valid, fps):
    """Clear the weaker side of any implausible step left between drawn positions, and long bridges."""
    stack = []
    for i, f in enumerate(out):
        if not f.get('ball'):
            continue
        keep = True
        while stack and _bad_step(H, valid, fps, stack[-1], out[stack[-1]]['ball'], i, out[i]['ball']):
            j = stack[-1]
            if out[j].get('conf', 0) < out[i].get('conf', 0):
                out[j] = dict(frame=j, ball=None, conf=0.0); stack.pop()
            else:
                out[i] = dict(frame=i, ball=None, conf=0.0); keep = False; break
        if keep:
            stack.append(i)
    i, n = 0, len(out)
    while i < n:
        if out[i].get('ball') and out[i].get('interpolated'):
            j = i
            while j < n and out[j].get('ball') and out[j].get('interpolated'):
                j += 1
            a = i - 1 if i > 0 and out[i - 1].get('ball') else i
            b = j if j < n and out[j].get('ball') else j - 1
            pa, pb = out[a]['ball'], out[b]['ball']
            if math.hypot(pb[0] - pa[0], pb[1] - pa[1]) > 250:
                for k in range(i, j):
                    out[k] = dict(frame=k, ball=None, conf=0.0)
            i = j
        else:
            i += 1


STILL_YD = 0.15
STILL_MIN = 8
STILL_TAGS = ('continues_to_kept_same_spot', 'continues_from_kept_same_spot', 'stationary_gap_fill',
              'stick_hold_0636', 'departs_to_kept_trajectory', 'departure_bridge_0636', 'stick_hold',
              'departure_bridge')
BRIDGE_TAGS = ('departure_bridge', 'departure_bridge_0636', 'departs_to_kept_trajectory')


def _tag(f):
    return f.get('restored_v3c') or f.get('restored_v4') or f.get('restored')


def check_still_runs(out, H, valid, pt, fps):
    """A ball that sits perfectly still on the pitch is either held at a stick or a mark on the turf.
    Keep it as a stick hold only when a player is in reach and the same path moves on or off that spot;
    otherwise leave those frames without a ball."""
    ids = [i for i, f in enumerate(out) if f.get('ball') and valid[i]]
    if not ids:
        return
    Q = project_many(H, np.array(ids), np.array([out[i]['ball'] for i in ids], float))
    step = MAX_SPEED / fps
    seg = [0]
    for k in range(1, len(ids)):
        g = ids[k] - ids[k - 1]
        brk = g > CARRY + 1 or math.hypot(Q[k, 0] - Q[k - 1, 0], Q[k, 1] - Q[k - 1, 1]) > step * g
        seg.append(seg[-1] + brk)
    seg = np.array(seg)
    sb = np.searchsorted(seg, np.arange(seg[-1] + 2))
    X, Y = Q[:, 0].tolist(), Q[:, 1].tolist()
    k, n = 0, len(ids)
    while k < n:
        j = k + 1
        while j < n and ids[j] - ids[j - 1] <= 5 and math.hypot(X[j] - X[k], Y[j] - Y[k]) <= STILL_YD:
            j += 1
        if j - k < STILL_MIN:
            k += 1
            continue
        run = ids[k:j]
        kk, jj = k, j
        tags = [_tag(out[i]) for i in run]
        bridges = [t for t in tags if t in BRIDGE_TAGS]
        # A bridge leaving the spot is not a still-ball decision: judge the frames before it on their own.
        if bridges and not any(t in STILL_TAGS and t not in BRIDGE_TAGS for t in tags):
            first = next(q for q, i in enumerate(run) if _tag(out[i]) in BRIDGE_TAGS)
            jj = k + first
            run = ids[k:jj]
            tags = tags[:first]
        m = np.median(Q[kk:jj], 0) if run else None
        if len(run) >= STILL_MIN and math.hypot(m[0] - 50.0, m[1] - 30.0) > 3.0 and not any(t in STILL_TAGS for t in tags):
            fi = np.array(run)
            g3 = (fi // 3) * 3
            src = np.where(pt['idx'][g3 + 1] > pt['idx'][g3], g3, fi)
            near = attention(pt, src, Q[kk:jj])[0]
            s0, s1 = sb[seg[k]], sb[seg[k] + 1]
            moved = float(np.hypot(*(Q[s0:s1] - m).T).max())
            held = sum(1 for i in run if not out[i].get('plausibility') and not out[i].get('interpolated'))
            if (near <= STICK_YD).mean() >= 0.5 and (moved >= STICK_YD or held >= len(run) / 2):
                for i in run:
                    out[i] = dict(out[i], restored='stick_hold')
            else:
                for i in run:
                    out[i] = dict(frame=i, ball=None, conf=0.0)
        k = j


def smooth(ball, low, tracks, H, valid):
    fps = float(ball.get('fps') or 29.97)
    frames = ball['frames']
    n = len(frames)
    fi, P, xy, conf, drawn = gather(ball, low, H, valid)
    # players move little in a tenth of a second, so read them on a 3-frame grid
    grid = (fi // 3) * 3
    want = np.zeros(n + 3, bool)
    want[grid] = True
    want[np.maximum(grid - 9, 0)] = True
    pt = player_table(tracks, H, valid, want)
    src = np.where(pt['idx'][grid + 1] > pt['idx'][grid], grid, fi)
    near, crowd, close = attention(pt, src, P)
    spots = learn_distractors(fi, P, near, fps)
    S = emission(P, conf, drawn, near, crowd, close, spots)
    path = viterbi(n, fi, P, S, fps)
    out = []
    for i, f in enumerate(frames):
        c = path[i]
        if not valid[i]:
            out.append(dict(f))
        elif c < 0:
            out.append(dict(frame=i, ball=None, conf=0.0))
        elif drawn[c]:
            out.append(dict(f))
        else:
            out.append(dict(frame=i, ball=[round(float(xy[c, 0]), 1), round(float(xy[c, 1]), 1)],
                            conf=round(float(conf[c]), 3), plausibility='candidate'))
    on = np.flatnonzero(path >= 0)
    for a, b in zip(on[:-1].tolist(), on[1:].tolist()):
        g = b - a - 1
        if not (0 < g <= FILL_GAP) or not valid[a:b + 1].all():
            continue
        ca, cb = path[a], path[b]
        d = float(np.hypot(*(P[cb] - P[ca])))
        if d / ((b - a) / fps) > MAX_SPEED * 0.75 or float(np.hypot(*(xy[cb] - xy[ca]))) > 240:
            continue
        seq = [tuple(xy[ca])]
        for i in range(a + 1, b):
            u = (i - a) / (b - a)
            seq.append(brt._unproject(H, i, P[ca] + u * (P[cb] - P[ca])))
        seq.append(tuple(xy[cb]))
        if any(math.hypot(q[0] - p[0], q[1] - p[1]) > 100 for p, q in zip(seq, seq[1:])):
            continue
        cf = round(float(min(conf[ca], conf[cb])), 3)
        for i, p in zip(range(a + 1, b), seq[1:-1]):
            out[i] = dict(frame=i, ball=[round(p[0], 1), round(p[1], 1)], conf=cf, interpolated=True,
                          restored='stationary_gap_fill' if d < 1.0 else 'departure_bridge')
    res = dict(ball)
    res['frames'] = out
    res = brt.fix_round_trips(res, tracks, H, valid)
    drop_jumps(res['frames'], H, valid, fps)
    check_still_runs(res['frames'], H, valid, pt, fps)
    drop_jumps(res['frames'], H, valid, fps)
    res['ball_plausibility'] = dict(distractors=spots)
    return res
