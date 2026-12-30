"""Ball round-trip detector and filter.

A round trip is an A -> B -> A excursion: the drawn ball leaves a spot, shows up far away, and
comes back to the same spot within about a second, at a speed a real ball does not manage.
Positions are in pitch yards when the homography is valid, otherwise in frame-scaled units.

fix_round_trips() removes an excursion only when the players back the anchor spot over the
excursion spot, and interpolates the gap between the two anchors in pitch space.
"""
import math

import numpy as np

WINDOW_S = 1.5          # longest A -> B -> A round trip, anchor to anchor
MIN_JUMP_YD = 8.0       # smallest excursion distance (the physics filter's relock distance)
RETURN_SHARE = 0.5      # the return anchor must be within this share of the excursion distance
MIN_ROUND_SPEED = 20.0  # yd/s: (out + back distance) / anchor-to-anchor time
APPROACH_RADIUS_YD = 12.0
APPROACH_MARGIN = 2.0   # yd/s by which players must close on the excursion faster than on the anchor
MAX_FILL_PX = 250.0     # longest interpolated bridge the QA jump guard accepts, at 1920 px width
MAX_FILL_STEP_PX = 100.0  # a bigger one-frame step on the filled path means the camera mapping jumped
FRAME_YD = 60.0         # fallback scale: a frame width is treated as about 60 yd


def _project(H, valid, fi, x, y):
    if H is None or fi >= len(H) or not valid[fi]:
        return None
    M = H[fi]
    w = M[2, 0] * x + M[2, 1] * y + M[2, 2]
    if abs(w) < 1e-9 or not math.isfinite(w):
        return None
    return ((M[0, 0] * x + M[0, 1] * y + M[0, 2]) / w, (M[1, 0] * x + M[1, 1] * y + M[1, 2]) / w)


def _unproject(H, fi, p):
    q = np.linalg.inv(H[fi]) @ np.array([p[0], p[1], 1.0])
    return float(q[0] / q[2]), float(q[1] / q[2])


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _points(frames, H, valid, width):
    """Drawn ball points as (frame, position, in_pitch)."""
    s = FRAME_YD / float(width)
    idx = [i for i, f in enumerate(frames) if f.get('ball')]
    if H is None or not idx:
        out = []
        for i in idx:
            b = frames[i]['ball']
            p = _project(H, valid, i, b[0], b[1])
            if p is not None:
                out.append((i, p, True))
            elif H is None:
                out.append((i, (b[0] * s, b[1] * s), False))
            else:
                out.append((i, None, False))
        return out
    fi = np.asarray(idx)
    xy = np.array([frames[i]['ball'] for i in idx], float)
    inside = fi < len(H)
    ok = np.zeros(len(fi), bool)
    ok[inside] = np.asarray(valid)[fi[inside]].astype(bool)
    M = np.zeros((len(fi), 3, 3))
    M[inside] = H[fi[inside]]
    x, y = xy[:, 0], xy[:, 1]
    # Same operations, in the same order, as _project, so the points are bit-identical.
    w = M[:, 2, 0] * x + M[:, 2, 1] * y + M[:, 2, 2]
    good = ok & (np.abs(w) >= 1e-9) & np.isfinite(w)
    with np.errstate(divide='ignore', invalid='ignore'):
        px = (M[:, 0, 0] * x + M[:, 0, 1] * y + M[:, 0, 2]) / w
        py = (M[:, 1, 0] * x + M[:, 1, 1] * y + M[:, 1, 2]) / w
    out = []
    for k, i in enumerate(idx):
        if good[k]:
            out.append((i, (float(px[k]), float(py[k])), True))
        else:
            b = frames[i]['ball']
            p = _project(H, valid, i, b[0], b[1])
            if p is not None:
                out.append((i, p, True))
            else:
                out.append((i, None, False))
    return out


def find_round_trips(frames, H=None, valid=None, fps=29.97, width=1920):
    pts = _points(frames, H, valid, width)
    win = WINDOW_S * fps
    found = []
    k = 0
    n = len(pts)
    while k < n - 2:
        fa, A, _ = pts[k]
        fb, B0, _ = pts[k + 1]
        if A is None or B0 is None or _dist(A, B0) < MIN_JUMP_YD:
            k += 1
            continue
        out = _dist(A, B0)
        j = k + 2
        hit = None
        while j < n and pts[j][0] - fa <= win:
            fc, C, _ = pts[j]
            if C is None:
                break
            if _dist(A, C) <= RETURN_SHARE * out:
                hit = j
                break
            j += 1
        if hit is None:
            k += 1
            continue
        fc, C, _ = pts[hit]
        exc = pts[k + 1:hit]
        back = _dist(exc[-1][1], C)
        ret = _dist(A, C)
        dev = []
        for fi, P, _ in exc:
            t = (fi - fa) / (fc - fa)
            dev.append(_dist(P, (A[0] + t * (C[0] - A[0]), A[1] + t * (C[1] - A[1]))))
        speed = (out + back) / ((fc - fa) / fps)
        if back >= MIN_JUMP_YD and min(dev) >= MIN_JUMP_YD * RETURN_SHARE and ret <= RETURN_SHARE * min(out, back) \
                and speed >= MIN_ROUND_SPEED:
            found.append(dict(anchor_in=fa, first=exc[0][0], last=exc[-1][0], anchor_out=fc, n=len(exc),
                              out_yd=round(out, 2), back_yd=round(back, 2), return_yd=round(ret, 2),
                              speed_yd_s=round(speed, 1), span_s=round((fc - fa) / fps, 2),
                              _A=A, _C=C, _B=exc[len(exc) // 2][1], _mid=exc[len(exc) // 2][0],
                              _exc=[e[0] for e in exc]))
            k = hit
            continue
        k += 1
    return found


def public(trip):
    return {k: v for k, v in trip.items() if not k.startswith('_')}


class Players:
    """Foot positions of drawn outfield players, looked up only on the frames asked for."""

    def __init__(self, tracks, H=None, valid=None, width=1920):
        self.rows = {f['win_frame']: f['tracks'] for f in tracks['frames']}
        self.H, self.valid, self.s = H, valid, FRAME_YD / float(width)

    def at(self, fi):
        out = {}
        for t in self.rows.get(fi, ()):
            if t.get('conf', 1.0) < 0.30 or t.get('team') not in ('A', 'B'):
                continue
            x1, _, x2, y2 = t['bbox']
            x = (x1 + x2) / 2
            p = _project(self.H, self.valid, fi, x, y2) if self.H is not None else (x * self.s, y2 * self.s)
            if p is not None:
                out[t['track_id']] = p
        return out


def _near(pl, spot):
    return min((_dist(p, spot) for p in pl.values()), default=math.inf)


def _approach(p0, p1, spot, dt):
    best = 0.0
    for tid, q in p1.items():
        if tid in p0:
            d1 = _dist(q, spot)
            if d1 <= APPROACH_RADIUS_YD:
                best = max(best, (_dist(p0[tid], spot) - d1) / dt)
    return best


def player_response(trip, players, fps):
    a, c, m = trip['anchor_in'], trip['anchor_out'], trip['_mid']
    pa, pc, pm = players.at(a), players.at(c), players.at(m)
    dt = (c - a) / fps
    near_anchor = min(_near(pa, trip['_A']), _near(pc, trip['_C']))
    near_exc = _near(pm, trip['_B'])
    app_anchor = _approach(pa, pc, trip['_A'], dt)
    app_exc = _approach(pa, pc, trip['_B'], dt)
    reject = near_exc > near_anchor and app_exc <= app_anchor + APPROACH_MARGIN
    r = lambda v: round(v, 2) if math.isfinite(v) else None
    return reject, dict(near_anchor_yd=r(near_anchor), near_excursion_yd=r(near_exc),
                        approach_anchor_yd_s=r(app_anchor), approach_excursion_yd_s=r(app_exc))


def fix_round_trips(ball, tracks, H=None, valid=None, fps=None, width=1920, use_players=True):
    fps = float(fps or ball.get('fps') or 29.97)
    frames = [dict(f) for f in ball['frames']]
    trips = find_round_trips(frames, H, valid, fps, width)
    players = Players(tracks, H, valid, width) if use_players and trips else None
    log = []
    for t in trips:
        reject, resp = player_response(t, players, fps) if players is not None else (True, {})
        row = dict(public(t), **resp, removed=reject)
        log.append(row)
        if not reject:
            continue
        a, c = t['anchor_in'], t['anchor_out']
        ba, bc = frames[a]['ball'], frames[c]['ball']
        conf = min(float(frames[a].get('conf') or 0), float(frames[c].get('conf') or 0))
        scale = width / 1920.0
        path = []
        for fi in range(a + 1, c):
            u = (fi - a) / (c - a)
            if H is None:
                path.append((ba[0] + u * (bc[0] - ba[0]), ba[1] + u * (bc[1] - ba[1])))
            elif valid[fi]:
                P = (t['_A'][0] + u * (t['_C'][0] - t['_A'][0]), t['_A'][1] + u * (t['_C'][1] - t['_A'][1]))
                path.append(_unproject(H, fi, P))
            else:
                path.append(None)
        seq = [ba] + path + [bc]
        fill = _dist(ba, bc) <= MAX_FILL_PX * scale and all(p is not None for p in path) and all(
            _dist(p, q) <= MAX_FILL_STEP_PX * scale for p, q in zip(seq, seq[1:]))
        row['filled'] = bool(fill)
        for fi, p in zip(range(a + 1, c), path):
            f = frames[fi]
            new = dict(frame=f.get('frame', fi), ball=None, conf=0.0)
            if f.get('ball'):
                new['ball_before_round_trip'] = f['ball']
            if fill and not f.get('turf_mark_check'):
                new.update(ball=[round(p[0], 1), round(p[1], 1)], conf=round(conf, 3), interpolated=True,
                           restored='stationary_gap_fill')
            new['round_trip_fix'] = 'interpolated' if new['ball'] else 'unknown'
            frames[fi] = new
    out = dict(ball)
    out['frames'] = frames
    out['round_trip_filter'] = dict(found=len(log), removed=sum(r['removed'] for r in log), trips=log)
    return out
