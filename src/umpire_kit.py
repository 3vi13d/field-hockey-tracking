"""Learn one umpire shirt cluster from this game and label matching tracks. No umpire colour prior.

Usage: umpire_kit.py ROOT --tracks T --drawn D --bands B --model M --video V --name N
"""
import argparse
import gc
import json
import os
import pickle
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asymmetric_kit_assignment import Kits, as_float, clear_name, residual_threshold, bbox_key
import seeded_team_assignment as tm

def features(s):
    """Shirt Lab with reduced lightness; hue remains available for shaded shirts."""
    s = np.asarray(s, float)
    c = s[..., 1:]
    n = np.linalg.norm(c, axis=-1, keepdims=True)
    return np.concatenate([s[..., :1] * .12, c * .5, 30. * c / (n + 5.)], axis=-1)

def fd(a, b):
    return np.linalg.norm(features(a) - features(b), axis=-1)

def _med(a):
    n = len(a)
    h = n // 2
    if n % 2:
        return np.partition(a, h, axis=0)[h]
    p = np.partition(a, (h - 1, h), axis=0)
    return np.mean(p[h - 1:h + 1], axis=0)

def shirt_median(a):
    """Same result as fast_median without building a masked array."""
    a = np.asarray(a, float)
    ok = np.isfinite(a)
    if ok.all():
        return _med(a)
    out = np.full(a.shape[1], np.nan)
    for j in range(a.shape[1]):
        c = a[ok[:, j], j]
        if len(c):
            out[j] = _med(c)
    return out

def group_tracks(T):
    groups = defaultdict(list)
    for f in T['frames']:
        fi = f['win_frame']
        for t in f['tracks']:
            groups[t['track_id']].append((fi, t))
    return groups

def extract(frame, bbox):
    x1, y1, x2, y2 = [int(round(z)) for z in bbox]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(frame.shape[1], x2); y2 = min(frame.shape[0], y2)
    h, w = y2-y1, x2-x1
    if h < 6 or w < 4:
        return [np.nan]*3
    c = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    ok = cv2.dilate(cv2.inRange(hsv, (30,40,30), (95,255,255)), np.ones((3,3),np.uint8)) == 0
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2Lab).astype(float)
    lab[..., 1:] -= 128

    ya, yb = int(.15*h), max(int(.15*h)+1, int(.45*h))
    shirt = np.zeros((h,w),bool); shirt[ya:yb, int(.25*w):max(int(.25*w)+1,int(.75*w))] = True
    mask = shirt & ok
    return np.median(lab[mask], axis=0).tolist() if mask.sum() >= 4 else [np.nan]*3

def decode(video, frames, fn):
    """Seek to each frame and apply fn(frame, image), splitting the seeks over a few readers."""
    frames = sorted(frames)
    def run(part):
        cap = cv2.VideoCapture(str(video))
        got = []
        try:
            for f in part:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
                ok, img = cap.read()
                if not ok:
                    raise RuntimeError(f'cannot read video frame {f}')
                got.append((f, fn(f, img)))
        finally:
            cap.release()
        return got
    n = min(4, len(frames))
    if n <= 1:
        return dict(run(frames))
    with ThreadPoolExecutor(n) as ex:
        parts = list(ex.map(run, [frames[i::n] for i in range(n)]))
    out = dict(x for p in parts for x in p)
    return {f: out[f] for f in frames}

def read_frames(video, requests):
    """Extract requested boxes by seeking to a limited number of frames."""
    got = decode(video, requests, lambda f, img: [(tid, extract(img, bb)) for tid, bb in requests[f]])
    return {(int(f), int(tid)): v for f, vals in got.items() for tid, v in vals}

def protected_goalkeeper(data, boxes, votes):
    roles = {t.get('team') for _,t in boxes}
    if 'gk' in roles or (votes and votes.most_common(1)[0][0] == 'gk'):
        return 'existing or adaptive goalkeeper'
    for _,t in boxes:
        p = data.profiles.get(str(t.get('profile_track_id')), {})
        if p.get('team') == 'gk':
            return 'profile or roster goalkeeper'
        rp = t.get('roster_profile') or {}
        if rp.get('player_name') in data.gk_names:
            return 'profile or roster goalkeeper'
    if roles - {'A','B'}:
        return 'track contains a non-player role'
    return None

def existing_requests(groups):
    # Existing umpire labels provide samples, but their colour is still measured today.
    existing = []
    for tid, boxes in groups.items():
        u = [(f,t) for f,t in boxes if t.get('team') == 'umpire']
        if u:
            existing.append((tid,u))
    existing.sort(key=lambda z: z[1][0][0])
    requests = defaultdict(list)
    if existing:
        # Spread samples over the game; at most 48 existing-umpire samples.
        n = min(48, sum(len(u) for _,u in existing))
        if len(existing) <= 48:
            for k in range(n):
                tid,u = existing[k % len(existing)]
                rep = k // len(existing)
                total = max(1, (n + len(existing)-1)//len(existing))
                f,t = u[min(len(u)-1, int((rep+.5)/total*len(u)))]
                requests[f].append((tid,t['bbox']))
        else:
            for k in np.linspace(0,len(existing)-1,48).astype(int):
                tid,u = existing[int(k)]
                f,t = u[len(u)//2]
                requests[f].append((tid,t['bbox']))
    return requests


def _residual(F, A, B):
    """Distance of a shirt from the segment joining the two learned team shirts."""
    v = B-A
    den = float(v @ v)
    p = float(np.clip(((F-A) @ v)/den, 0, 1)) if den > 1e-9 else 0.
    return float(np.linalg.norm(F-(A+p*v)))


class Umpires:
    def __init__(self, data, T, video, config, groups=None, pending=None):
        self.data = data
        self.limit = int((config.get('umpire') or {}).get('max_simultaneous', 2))
        if not 1 <= self.limit <= 2:
            raise ValueError('umpire limit must be 1 or 2')
        self.center = None
        self.radius = 0.
        if groups is None:
            groups = group_tracks(T)

        requests = existing_requests(groups) if pending is None else None
        self.video = video
        # Decode the existing umpire samples while the track shirts are measured.
        pool = ThreadPoolExecutor(1) if requests else None
        if pool is not None:
            pending = pool.submit(read_frames, video, requests)

        try:
            candidates = []
            tracks = []
            rows = _rows_by_track(data)
            shirts = data.X[:, 0]
            for tid, boxes in groups.items():
                if len(boxes) < 3:
                    continue
                r = rows.get(tid)
                if r is None or len(r) < 3:
                    continue
                players = [(f,t) for f,t in boxes if t.get('team') in ('A','B') and not t.get('staff')]
                if len(players) < 3:
                    continue
                ix = [i for i in map(r.get, [f for f,_ in players]) if i is not None]
                if len(ix) < 3:
                    continue
                shirt = shirt_median(shirts[ix])
                if not np.isfinite(shirt).all():
                    continue
                center_frame = int(_med(data.fi[ix]))
                tracks.append((tid,players,ix,shirt,center_frame))
            if tracks:
                F = features(np.array([x[3] for x in tracks]))
                CF = features(data.kits.W[:, :, 0])
                W = data.kits.indices([x[4] for x in tracks])
                tracks = [(tid,players,ix,shirt,_residual(F[k], CF[W[k], 0], CF[W[k], 1]))
                          for k, (tid,players,ix,shirt,_) in enumerate(tracks)]
            threshold = residual_threshold([x[4] for x in tracks])
            for tid,players,ix,shirt,res in tracks:
                if res <= threshold:
                    continue
                votes = Counter()
                for f,t in players:
                    lab = data.adaptive.get((f,_key(t['bbox'])))
                    if lab is not None:
                        votes[lab] += 1
                if protected_goalkeeper(data,groups[tid],votes):
                    continue
                candidates.append(dict(tid=int(tid),shirt=shirt,weight=float(np.sqrt(min(len(ix),300))),
                                       frames={f for f,_ in players},existing=False))
        finally:
            if pool is not None:
                pool.shutdown()

        self.existing_samples = pending.result() if pending is not None else {}
        by_existing = defaultdict(list)
        for (f,tid),shirt in self.existing_samples.items():
            if np.isfinite(shirt).all():
                by_existing[tid].append(shirt)
        for tid,vals in by_existing.items():
            # Keep separate samples when one existing track spans lighting changes,
            # but cap the influence of a long track.
            for sh in vals:
                candidates.append(dict(tid=int(tid),shirt=np.asarray(sh,float),
                                       weight=12./len(vals),frames=set(),existing=True))

        clusters = []
        if candidates:
            P = np.array([c['shirt'] for c in candidates])
            F = features(P)
            weights = np.array([c['weight'] for c in candidates])
            # Radius derives from the separation between this game's team shirts.
            Wc = data.kits.W
            seps = fd(Wc[:,0,0],Wc[:,1,0])
            seps = seps[np.isfinite(seps)]
            separation = float(np.median(seps)) if len(seps) else 40.
            search = max(10., .32*separation)
            remaining = np.ones(len(P),bool)
            for _ in range(6):
                if not remaining.any():
                    break
                best = -1.; best_j = None
                for a in range(0,len(P),256):
                    D = np.linalg.norm(F[a:a+256,None]-F[None,:],axis=2)
                    score = (D <= search) @ (weights*remaining)
                    score[~remaining[a:a+256]] = -1
                    j = int(np.argmax(score))
                    if score[j] > best:
                        best = float(score[j]); best_j = a+j
                if best_j is None:
                    break
                mask = (np.linalg.norm(F-F[best_j],axis=1) <= search) & remaining
                centre = np.median(P[mask],axis=0)
                mask = (np.linalg.norm(F-features(centre),axis=1) <= search) & remaining
                if not mask.any():
                    mask[best_j] = True
                centre = np.median(P[mask],axis=0)
                remaining[mask] = False
                counts = Counter()
                for j in np.flatnonzero(mask):
                    for f in candidates[j]['frames']:
                        if f % 5 == 0:
                            counts[f] += 1
                crowded = sum(v for v in counts.values() if v > self.limit)
                total = sum(counts.values())
                penalty = 1. - crowded/total if total else 1.
                clusters.append(dict(centre=centre,score=float(weights[mask].sum()*penalty),
                                     members=int(mask.sum()),
                                     existing_members=int(sum(candidates[j]['existing'] for j in np.flatnonzero(mask))),
                                     crowding_factor=float(penalty),mask=mask.copy()))
            clusters.sort(key=lambda c:-c['score'])

        if clusters and clusters[0]['members'] >= 2:
            chosen = clusters[0]
            self.center = np.asarray(chosen['centre'],float)
            P = np.array([c['shirt'] for c in candidates])
            # Match shaded and bright observations of the same learned shirt.
            # Radius is limited by distance to either team shirt.
            team_med = np.array([shirt_median(data.kits.W[:,j,0]) for j in range(2)])
            team_dist = fd(team_med,self.center)
            team_dist = team_dist[np.isfinite(team_dist)]
            limit = .65*float(team_dist.min()) if len(team_dist) else search*1.5
            self.radius = float(min(limit, search*1.5))
            near = fd(P,self.center) <= self.radius
            if near.sum() >= 2:
                refined = np.median(P[near],axis=0)
                if np.isfinite(refined).all():
                    self.center = refined
            self.report = dict(learned_shirt_lab=tm.clean_json(self.center),
                               learned_shirt_hex=tm.lab_hex(self.center),
                               radius=self.radius, candidate_threshold=threshold,
                               existing_umpire_samples=len(self.existing_samples),
                               colour_prior=None,
                               clusters=[dict(lab=tm.clean_json(c['centre']),hex=tm.lab_hex(c['centre']),
                                              score=round(c['score'],2),members=c['members'],
                                              existing_members=c['existing_members'],
                                              crowding_factor=round(c['crowding_factor'],3)) for c in clusters])
        else:
            self.report = dict(learned_shirt_lab=None,colour_prior=None,
                               existing_umpire_samples=len(self.existing_samples),clusters=[])
        self.report['max_simultaneous'] = self.limit

    def center_f(self):
        c = getattr(self, '_cf', None)
        if c is None or c[0] is not self.center:
            c = self._cf = (self.center, features(self.center))
        return c[1]

    def match(self,X,frames):
        if self.center is None or len(X) == 0:
            return False
        sh = np.asarray(X,float)[:,0]
        ok = np.isfinite(sh).all(axis=1)
        if ok.sum() < 3:
            return False
        sh = sh[ok]
        med = _med(sh)
        if not np.linalg.norm(features(med) - self.center_f()) <= self.radius:
            return False
        ff = np.asarray(frames,int)[ok]
        C = self.data.kits.W[self.data.kits.indices(ff),:,0]
        F = features(sh)
        du = np.linalg.norm(F - self.center_f(), axis=-1)
        da = np.linalg.norm(F - features(C[:,0]), axis=-1); db = np.linalg.norm(F - features(C[:,1]), axis=-1)
        good = (du <= self.radius) & (du < da) & (du < db)
        return bool(np.mean(good) >= .60)


NO_KIT = 'no full kit match'


def _team_closer(data, umpires, X, frames):
    sh = X[:, 0]
    C = data.kits.W[data.kits.indices(frames), :, 0]
    du = fd(sh, umpires.center)
    return du >= np.fmin(fd(sh, C[:, 0]), fd(sh, C[:, 1]))


def switched_edges(data, umpires, tid, players, n):
    """Frames at either end of an umpire track where the track has moved onto a player.

    An end counts as switched when its shirt reads closer to a team kit than to the umpire kit,
    either for n samples in a row or on a detection run cut off from the rest by a gap."""
    seq = []
    for f, t in players:
        i = data.row.get((f, tid))
        if i is None or t.get('interpolated') or not np.isfinite(data.X[i, 0]).all():
            continue
        seq.append((f, i))
    if not seq:
        return set()
    fr = np.array([f for f, _ in seq])
    X = data.X[[i for _, i in seq]]
    team = _team_closer(data, umpires, X, fr)
    lo, hi = players[0][0], players[-1][0]
    # Detection runs separated by gaps or interpolated boxes.
    runs, prev = [], None
    for f, t in players:
        if t.get('interpolated'):
            prev = None
            continue
        if prev is None or f - prev > 1:
            runs.append([f, f])
        runs[-1][1] = f
        prev = f
    start, stop = lo, hi
    for side in (0, 1):
        order = range(len(fr)) if side == 0 else range(len(fr) - 1, -1, -1)
        order = list(order)
        k = 0
        while k < len(order) and not (k + n <= len(order) and not any(team[j] for j in order[k:k + n])):
            k += 1
        if k == len(order):
            continue
        cut = None
        if sum(team[j] for j in order[:k]) >= n:
            cut = int(fr[order[k]])
        rs = runs if side == 0 else runs[::-1]
        for r in rs[:-1]:
            m = (fr >= r[0]) & (fr <= r[1])
            if not m.any():
                break
            med = np.median(X[m], 0)[None]
            if not _team_closer(data, umpires, med, np.array([r[0]]))[0]:
                break
            nxt = rs[rs.index(r) + 1]
            c = nxt[0] if side == 0 else nxt[1]
            cut = c if cut is None else (max(cut, c) if side == 0 else min(cut, c))
        if cut is not None:
            if side == 0:
                start = cut
            else:
                stop = cut
    if start > stop:
        return set()
    return {f for f, _ in players if f < start or f > stop}



HANDOVER_IOU = 0.60  # same-body overlap used by the umpire handover check
MIN_CONF = 0.30


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def _pair_handovers(f1, f2, UA, UB, out):
    A, B = f1['tracks'], f2['tracks']
    ia = {t['track_id'] for t in A}
    ib = {t['track_id'] for t in B}
    for x in A:
        ux = x.get('team') == 'umpire'
        if not ux and not UB:
            continue
        if x.get('conf', 1) < MIN_CONF:
            continue
        for y in (B if ux else UB):
            if (y.get('team') == 'umpire') == ux or x['track_id'] == y['track_id'] or y.get('conf', 1) < MIN_CONF:
                continue
            if x['track_id'] in ib and y['track_id'] in ia:
                continue
            if _iou(x['bbox'], y['bbox']) < HANDOVER_IOU:
                continue
            out.append((y['track_id'], f2['win_frame'], x) if ux else (x['track_id'], f1['win_frame'], y))


def _visible_umpires(fr):
    return [t for t in fr['tracks'] if t.get('team') == 'umpire' and t.get('conf', 1) >= MIN_CONF]


def handovers(frames, only=None):
    """(player track, frame, umpire box) where a player box takes over or gives way to an umpire box in place."""
    out = []
    idx = range(len(frames) - 1) if only is None else sorted(i for i in only if 0 <= i < len(frames) - 1)
    seen = {}
    for i in idx:
        f1, f2 = frames[i], frames[i + 1]
        if f2['win_frame'] - f1['win_frame'] != 1:
            continue
        UA = seen.pop(i, None)
        if UA is None:
            UA = _visible_umpires(f1)
        UB = _visible_umpires(f2)
        seen[i + 1] = UB
        if UA or UB:
            _pair_handovers(f1, f2, UA, UB, out)
    return out


def _clean_row(data, f, tid, t):
    """Row of this box's own clean detection sample, or None for guesses and empty samples."""
    i = data.row.get((f, tid))
    if i is None or t.get('interpolated') or data.clean_guess[i]:
        return None
    return i if np.isfinite(data.clean[i]).all() else None


def umpire_samples(data, frames):
    """Clean shirt rows of the tracks already matched to the learned umpire kit, in frame order."""
    ix = []
    for fr in frames:
        fi = fr['win_frame']
        for t in fr['tracks']:
            if t.get('rules_reason') == 'learned umpire kit' and t.get('conf', 1) >= MIN_CONF:
                i = _clean_row(data, fi, t['track_id'], t)
                if i is not None:
                    ix.append(i)
    ix = np.asarray(ix, int)
    return ix[np.argsort(data.fi[ix], kind='stable')]


def local_centre(data, umpires, samples, f):
    """The learned umpire kit in the lighting around frame f, over one team-kit window."""
    half = data.kits.step // 2
    fi = data.fi[samples]
    lo, hi = np.searchsorted(fi, f - half), np.searchsorted(fi, f + half, 'right')
    if hi - lo < 3:
        return umpires.center
    return np.median(data.clean[samples[lo:hi]], axis=0)


def _kit_match(data, umpires, sh, frames, centre=None):
    """The learned-kit test of Umpires.match, for pieces that may be shorter than three samples."""
    if len(sh) == 0:
        return False
    C = data.kits.W[data.kits.indices(frames), :, 0]
    cen = umpires.center if centre is None else centre
    du = fd(sh, cen)
    good = (du <= umpires.radius) & (du < fd(sh, C[:, 0])) & (du < fd(sh, C[:, 1]))
    return bool(fd(np.median(sh, axis=0), cen) <= umpires.radius and np.mean(good) >= .60)


def _lower_body(b, u):
    """True when box b starts inside the shirt band of umpire box u and ends near its feet."""
    uh = u[3] - u[1]
    if uh <= 0:
        return False
    top = (b[1] - u[1]) / uh
    return .15 <= top < .45 and abs(b[3] - u[3]) < .15 * uh


def _fragment_shirt(img, b, u, others):
    """Clean shirt colour of a lower-body box, read where the umpire's shirt band crosses it."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [int(round(z)) for z in b]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    yb = min(y2, int(u[1] + .45 * (u[3] - u[1]))) - y1
    w = x2 - x1
    if yb <= 0 or w < 4:
        return [np.nan] * 3
    c = img[y1:y1 + yb, x1:x2]
    ok = cv2.dilate(cv2.inRange(cv2.cvtColor(c, cv2.COLOR_BGR2HSV), (30, 40, 30), (95, 255, 255)),
                    np.ones((3, 3), np.uint8)) == 0
    for o in others:
        ox1, oy1, ox2, oy2 = [int(round(z)) for z in o]
        ix1, iy1, ix2, iy2 = max(x1, ox1), max(y1, oy1), min(x2, ox2), min(y1 + yb, oy2)
        if ix1 < ix2 and iy1 < iy2:
            ok[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1] = False
    xa, xb = int(.25 * w), max(int(.25 * w) + 1, int(.75 * w))
    m = ok[:, xa:xb]
    if m.sum() < max(4, .15 * m.size):
        return [np.nan] * 3
    px = cv2.cvtColor(c[:, xa:xb], cv2.COLOR_BGR2Lab)[m].astype(float)
    return [float(np.median(px[:, 0])), float(np.median(px[:, 1])) - 128.0, float(np.median(px[:, 2])) - 128.0]


def follow_handovers(data, umpires, T, drawn, load, n, groups=None):
    """Carry the umpire label onto the piece of a neighbouring track that is the same umpire.

    The piece is the run of real detections around the handover, bounded by interpolated boxes
    and by gaps longer than n frames. It becomes an umpire only when its own clean detections
    match the learned umpire kit and no name is drawn on it. A piece of a longer track gets its
    own track id."""
    if groups is None:
        groups = group_tracks(T)
    frames = T['frames']
    by = {fr['win_frame']: fr['tracks'] for fr in frames}
    pos = {fr['win_frame']: i for i, fr in enumerate(frames)}
    next_id = max(groups, default=0) + 1
    moved = []
    seen = set()
    samples = umpire_samples(data, frames)
    only = None

    def detected(t):
        return not t.get('interpolated')

    while True:
        todo = [h for h in handovers(frames, only) if h[:2] not in seen]
        if not todo:
            break
        # Only pairs next to a carried box can change before the next pass.
        only = set()
        for tid, f, ump in todo:
            seen.add((tid, f))
            boxes = groups.get(tid)
            if not boxes:
                continue
            k = next((i for i, (g, _) in enumerate(boxes) if g == f), None)
            if k is None or boxes[k][1].get('team') == 'umpire' or not detected(boxes[k][1]):
                continue
            a = b = k
            while a > 0 and boxes[a][0] - boxes[a - 1][0] <= n + 1 and detected(boxes[a - 1][1]):
                a -= 1
            while b + 1 < len(boxes) and boxes[b + 1][0] - boxes[b][0] <= n + 1 and detected(boxes[b + 1][1]):
                b += 1
            piece = boxes[a:b + 1]
            if any(t.get('team') not in ('A', 'B') or t.get('staff') or t.get('rules_from') == 'gk' for _, t in piece):
                continue
            if any(drawn.get((g, tid)) is not None for g, _ in piece):
                continue
            edge = set()
            ub = ump['bbox']
            cen = local_centre(data, umpires, samples, f)
            ix = [i for i in (_clean_row(data, g, tid, t) for g, t in piece) if i is not None]
            lower = not (ix and _kit_match(data, umpires, data.clean[ix], data.fi[ix], cen))
            if lower and not _lower_body(boxes[k][1]['bbox'], ub):
                continue
            if lower:
                # Only the lower-body boxes next to the handover belong to this fragment.
                lo = hi = k - a
                while lo > 0 and _lower_body(piece[lo - 1][1]['bbox'], ub):
                    lo -= 1
                while hi + 1 < len(piece) and _lower_body(piece[hi + 1][1]['bbox'], ub):
                    hi += 1
                a, b = a + lo, a + hi
                piece = boxes[a:b + 1]
                if getattr(umpires, 'video', None) is None:
                    continue
                # A fragment drawn beside the umpire's own box would be a second box on one umpire.
                if any(o['track_id'] == ump['track_id'] and o.get('conf', 1) >= MIN_CONF for g, _ in piece for o in by[g]):
                    continue
                picks = dict(piece[::max(1, len(piece) // n)])

                def shirt_at(g, img, picks=picks, ub=ub, ump=ump):
                    t = picks[g]
                    others = [o['bbox'] for o in by[g] if o is not t and o['track_id'] != ump['track_id']
                              and o.get('conf', 1) >= MIN_CONF]
                    return np.asarray(_fragment_shirt(img, t['bbox'], ub, others), float)
                sh, fr = [], []
                for g, m in decode(umpires.video, picks, shirt_at).items():
                    if np.isfinite(m).all():
                        sh.append(m); fr.append(g)
                if not _kit_match(data, umpires, np.asarray(sh, float).reshape(-1, 3), np.asarray(fr, int), cen):
                    continue
            else:
                # Ends whose clean detections read as a player are hidden, as on any umpire track.
                view = SimpleNamespace(X=data.clean[:, None], row=data.row, kits=data.kits)
                edge = switched_edges(view, SimpleNamespace(center=cen), tid, piece, n)
                if f in edge:
                    continue
            if not all(load[g] < umpires.limit for g, _ in piece):
                continue
            new_id = tid if len(piece) == len(boxes) else next_id
            if new_id != tid:
                next_id += 1
                groups[tid] = boxes[:a] + boxes[b + 1:]
                groups[new_id] = piece
            for g, t in piece:
                only.update((pos[g] - 1, pos[g]))
                load[g] += 1
                t['track_id'] = new_id
                t['rules_from'] = t['team']
                t['rules_reason'] = 'umpire handover'
                t['team'] = 'umpire'
                t['kit_confirmed_umpire'] = True
                if g in edge:
                    t['rules_from_conf'] = t.get('conf', 1)
                    t['conf'] = 0.0
                clear_name(t)
            moved.append(dict(tid=int(tid), new_tid=int(new_id), start=piece[0][0], end=piece[-1][0], boxes=len(piece), hidden_edge=len(edge)))
    return moved


def _rows_by_track(data):
    rows = getattr(data, '_rows', None)
    if rows is None:
        rows = defaultdict(dict)
        for (f, t), i in data.row.items():
            rows[t][f] = i
        data._rows = rows
    return rows


def apply_umpires(data, umpires, T, D, n_switch=3, groups=None):
    """Label whole tracks that match the learned umpire shirt, at most umpires.limit per frame."""
    if groups is None:
        groups = group_tracks(T)
    load = Counter()
    found, protected = [], Counter()
    rows = _rows_by_track(data)
    for tid, boxes in groups.items():
        players = []
        for f, t in boxes:
            team = t.get('team')
            if team == 'A' or team == 'B':
                if not t.get('staff') or t.get('rules_reason') == NO_KIT:
                    players.append((f, t))
            elif team == 'umpire' and not t.get('staff'):
                load[f] += 1
        if len(players) < 3:
            continue
        r = rows.get(tid)
        if r is None:
            continue
        # Interpolated boxes are guesses and can sit on background, so only detections are read.
        all_ix = [i for f, t in players if (i := r.get(f)) is not None and not t.get('interpolated')]
        if len(all_ix) < 3:
            continue
        ix = all_ix[::5]
        if len(ix) < 3:
            ix = all_ix
        if not umpires.match(data.X[ix], data.fi[ix]):
            continue
        votes = Counter()
        for f, t in players:
            lab = data.adaptive.get((f, bbox_key(t['bbox'])))
            if lab is not None:
                votes[lab] += 1
        reason = protected_goalkeeper(data, boxes, votes)
        if reason is None and any(t.get('rules_from') == 'gk' or t.get('gk_side') for _, t in boxes):
            reason = 'existing or adaptive goalkeeper'
        if reason:
            protected[reason] += 1
            continue
        found.append((tid, players))
    drawn = dict(D['drawn'])
    changes, rejected = [], []
    for tid, players in sorted(found, key=lambda z: (-len(z[1]), int(z[0]))):
        if not all(load[f] < umpires.limit for f, _ in players):
            rejected.append(int(tid))
            continue
        old = Counter(t['team'] for _, t in players).most_common(1)[0][0]
        edge = switched_edges(data, umpires, tid, players, n_switch)
        for f, t in players:
            load[f] += 1
            if t.get('staff'):
                t['conf'] = t.pop('conf_before_staff', 1)
                t.pop('team_before_staff', None)
                t.pop('staff', None)
            t['rules_from'] = t['team']
            t['rules_reason'] = 'learned umpire kit'
            t['team'] = 'umpire'
            t['kit_confirmed_umpire'] = True
            if f in edge:
                t['rules_from_conf'] = t.get('conf', 1)
                t['conf'] = 0.0
            clear_name(t)
            if drawn.get((f, tid)) is not None:
                drawn[(f, tid)] = None
        changes.append(dict(tid=int(tid), old=old, boxes=len(players), start=players[0][0], end=players[-1][0],
                            frame=players[len(players) // 2][0], hidden_edge=len(edge)))
    moved = follow_handovers(data, umpires, T, drawn, load, n_switch, groups) if changes else []
    out = dict(D)
    out['drawn'] = drawn
    report = dict(umpire_model=umpires.report, changes=changes, handovers=moved, cap_rejected_tracks=rejected,
                  protected=dict(protected), max_umpires_per_frame=max(load.values(), default=0))
    return out, T, report


def _key(bb):
    return (round(float(bb[0]), 1), round(float(bb[1]), 1), round(float(bb[2]), 1), round(float(bb[3]), 1)) if len(bb) == 4 else bbox_key(bb)


class Adaptive:
    """Raw team label of a box, keyed by (frame, bbox_key) and built only for frames that are asked about."""
    def __init__(self, root):
        self.root = root
        self.frames = None
        self.done = {}

    def _index(self):
        path = os.path.join(self.root, '_pipeline/tracks_pitch_filtered.json')
        with open(path) as f:
            text = f.read()
        with open(os.path.join(self.root, '_pipeline/teams_raw_v2.json')) as f:
            self.teams = json.load(f)['teams']
        self.frames = defaultdict(list)
        start = text.find('"frames": [')
        marks = [(m.start(), int(m.group(1))) for m in re.finditer(r'\{"win_frame": (\d+), "tracks": \[', text)]
        if start >= 0 and marks and marks[0][0] == start + 11 and len(marks) == len(self.teams) \
                and all(text[o - 2:o] == ', ' for o, _ in marks[1:]) \
                and text[json.JSONDecoder().raw_decode(text, marks[-1][0])[1]] == ']':
            # Decode only the frames that are asked about.
            self.text, self.dec = text, json.JSONDecoder()
            for i, (o, k) in enumerate(marks):
                self.frames[k].append((i, o))
            return
        self.text = None
        for i, f in enumerate(json.loads(text)['frames']):
            self.frames[f.get('win_frame', i)].append((i, f['tracks']))

    def get(self, key, default=None):
        if self.frames is None:
            self._index()
        k, bb = key
        m = self.done.get(k)
        if m is None:
            m = {}
            for i, tracks in self.frames.get(k, ()):
                if self.text is not None:
                    tracks = self.dec.raw_decode(self.text, tracks)[0]['tracks']
                teams = self.teams[i]
                for j, t in enumerate(tracks):
                    b = t['bbox']
                    x = round(float(b[0]), 1)
                    m.setdefault(x, []).append((b, teams[j]))
            self.done[k] = m
        # The last matching box wins, as in a dict built in order.
        for b, lab in reversed(m.get(bb[0], ())):
            if _key(b) == bb:
                return lab
        return default


def load_data(root, bands, model, clean_bands=None, roster_path='_pipeline/home_roster.json'):
    with np.load(bands) as z:
        R = z['rows']
    X = R[:, 4:13].astype(float).reshape(-1, 3, 3)
    fi, tid = R[:, 0].astype(int), R[:, 1].astype(int)
    row = {(f, t): i for i, (f, t) in enumerate(zip(fi.tolist(), tid.tolist()))}
    with np.load(os.path.join(root, '_pipeline/pitch_H.npz')) as z:
        fps = float(z['fps'])
    kits = Kits(as_float(json.load(open(model))['windows']), tm.learned_scale(X), fps)
    profiles = json.load(open(os.path.join(root, '_pipeline/player_profiles.json')))['tracks']
    roster = json.load(open(os.path.join(root, roster_path)))
    gk_names = {(p.get('first_name', '') + ' ' + p.get('last_name', '')).strip()
                for p in roster.get('goalkeepers', []) if isinstance(p, dict)}
    C = R
    if clean_bands:
        with np.load(clean_bands) as z:
            C = z['rows']
        if C.shape != R.shape or not np.array_equal(C[:, :2], R[:, :2]):
            raise ValueError('clean bands do not line up with the bands')
    return SimpleNamespace(X=X, fi=fi, tid=tid, row=row, kits=kits, profiles=profiles, gk_names=gk_names,
                           adaptive=Adaptive(root), clean=C[:, 4:7].astype(float), clean_guess=C[:, 3].astype(bool))


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root')
    for k in ('tracks', 'drawn', 'bands', 'model', 'video'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--game-config', help='per-game config with kit_switch_frames')
    ap.add_argument('--roster', default='_pipeline/home_roster.json', help='roster with goalkeepers, relative to ROOT')
    ap.add_argument('--name', default='umpire')
    return ap.parse_args(argv)


def compute(a, T, D, early=None):
    """Run the umpire kit on loaded tracks and drawn names.

    early is an optional (requests, future) for samples decoded ahead of time; it is used only when
    the requests are exactly the ones this input needs."""
    root = os.path.abspath(a.root)
    groups = group_tracks(T)
    requests = existing_requests(groups)
    with ThreadPoolExecutor(1) as pool:
        pending = None
        if requests:
            pending = early[1] if early is not None and early[0] == requests else pool.submit(read_frames, a.video, requests)
        if D is None:
            D = pickle.load(open(a.drawn, 'rb'))
        cfg = json.load(open(a.game_config)) if a.game_config else {}
        clean_bands = os.path.join(root, cfg['bands']) if cfg.get('bands') else None
        data = load_data(root, a.bands, a.model, clean_bands, a.roster)
        # Learn from the same boxes that may be labelled.
        hidden = [t for boxes in groups.values() for _, t in boxes if t.get('staff') and t.get('rules_reason') == NO_KIT]
        for t in hidden:
            t['staff'] = False
        umpires = Umpires(data, T, a.video, {}, groups, pending)
        for t in hidden:
            t['staff'] = True
    n_switch = 3
    if a.game_config:
        n_switch = cfg.get('kit_switch_frames')
        if isinstance(n_switch, bool) or not isinstance(n_switch, int) or n_switch < 1:
            raise ValueError('kit_switch_frames must be a positive integer in the game config')
    return apply_umpires(data, umpires, T, D, n_switch, groups)


def main(argv=None):
    a = parse(argv)
    root = os.path.abspath(a.root)
    sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), root]
    import safe_output as wg
    gc_on = gc.isenabled()
    gc.disable()
    try:
        T = json.load(open(a.tracks))
        D2, T2, rep = compute(a, T, None)
        run = wg.new_run_dir(root, 'umpire_kit')
        wg.set_run_dir(run)
        with wg.guarded_open(wg.out_path(f'tracks_local_{a.name}.json'), 'w') as f:
            f.write(json.dumps(T2))
        wg.dump_pickle(D2, wg.out_path(f'{a.name}_drawn.pkl'))
        wg.dump_json(tm.clean_json(rep), wg.out_path('umpire_report.json'), indent=1)
    finally:
        if gc_on:
            gc.enable()
    print(run)
    print(json.dumps(dict(changes=len(rep['changes']), rejected=len(rep['cap_rejected_tracks']),
                          max=rep['max_umpires_per_frame'], kit=rep['umpire_model'].get('learned_shirt_hex'))))


if __name__ == '__main__':
    main()
