"""Rules of the game constraint layer applied after naming.

Roles are decided once per track so labels do not flip inside a track. The offline stage writes a
lookup that apply_rules applies to the drawn names and tracks. rules_constraints is the matching
QA check for the count rules.
"""
import argparse
import gc
import json
import math
import os
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asymmetric_kit_assignment import Kits, as_float, clear_name, residual_threshold
from seeded_team_assignment import learned_scale

PITCH_LEN, GOAL_Y, GOAL_HALF_W, CIRCLE_R, LEGAL_DEPTH = 100.0, 26.6667, 2.0, 16.0, 25.0
MIN_CONF = 0.30
TEAMS = ('A', 'B')
GK_TAGS = ('gk', 'A_gk', 'B_gk', 'gk_A', 'gk_B', 'A_goalkeeper', 'B_goalkeeper')
GK_SET = frozenset(GK_TAGS)
PART_FLOOR = 1.5
PART_PCT = 90
SHADOW_HEAD_PCT = 10
MIN_SAMPLES = 5
SAME_LOOK = 1.5
PROMOTE_MIN = 0.7
MIN_GK_SAMPLES = 3
GAINS = (1.0, 0.85, 0.7, 0.6, 0.5)
PADS_MIN = 0.60
WEIGHTS = (0.4, 0.3, 0.3)
KEEP_MIN = 0.35
PROMOTE_PRIOR = 0.5
OFF_MARGIN, OFF_SHARE, OFF_MIN = 0.15, 0.8, 8
STATIC_YD = 2.5
MAX_PLAYERS, MAX_UMPIRES = 11, 2
IMAGE_H = 1080
SOURCE_RANK = {'piece_confirmed': 3, 'single_digit_clean': 2}


def visible(t):
    return t.get('conf', 1) >= MIN_CONF and not t.get('staff')


def is_gk(team):
    return team in GK_SET


def number_of(v):
    return None if v is None else str(v[0] if isinstance(v, (tuple, list)) else v)


def project(H, valid, fi, bb):
    if fi >= len(H) or not valid[fi]:
        return None
    x, y, w = (H[fi] @ np.array([(bb[0] + bb[2]) / 2.0, bb[3], 1.0])).tolist()
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(w)) or abs(w) < 1e-9:
        return None
    return x / w, y / w


def end_of(x):
    return 0 if x < PITCH_LEN / 2 else 1


def position_prior(x, y):
    """1 inside the shooting circle, falling to 0 at the 25-yard line."""
    depth = abs(x - (0.0 if end_of(x) == 0 else PITCH_LEN))
    if depth >= LEGAL_DEPTH:
        return 0.0
    outside = math.hypot(depth, max(0.0, abs(y - GOAL_Y) - GOAL_HALF_W)) - CIRCLE_R
    return float(np.clip(1.0 - max(0.0, outside) / (LEGAL_DEPTH - CIRCLE_R), 0.0, 1.0))


def kit_distances(col, C, scale, shadowed=False):
    """Per-part standardised distance to one team cluster, with optional shadow compensation."""
    best = None
    for g in (GAINS if shadowed else GAINS[:1]):
        c = np.array(C, float)
        c[:, 0] *= g
        c[:, 1:] *= g ** 0.5
        d = np.sqrt((((col - c) / scale) ** 2).sum(-1))
        m = np.nanmean(d) if np.isfinite(d).any() else np.inf
        if best is None or m < best[0]:
            best = (m, d)
    return best[1]


def matches_kit(d, tol, mean_tol=np.inf):
    seen = np.isfinite(d)
    return bool(seen.any() and np.all(d[seen] <= np.asarray(tol)[seen]) and d[seen].mean() <= mean_tol)


def _median0(a):
    """Same result as np.median(a, 0) for finite values."""
    n = len(a)
    h = n // 2
    if n % 2:
        return np.partition(a, h, axis=0)[h]
    p = np.partition(a, (h - 1, h), axis=0)
    return np.mean(p[h - 1:h + 1], axis=0)


def track_kit(X, cut_bottom=False):
    col = np.full((3, 3), np.nan)
    for j in range(3):
        ok = np.isfinite(X[:, j]).all(1)
        if ok.sum() >= 2 and ok.mean() >= 0.2:
            col[j] = _median0(X[ok, j])
    if cut_bottom:
        # With the feet out of frame the bands shift down, so the lowest one shows the shorts.
        if np.isfinite(col[2]).all():
            col[1] = col[2]
        col[2] = np.nan
    return col


def off_pitch(rels):
    rels = np.asarray(rels, float)
    if len(rels) < OFF_MIN:
        return False
    return bool((rels > OFF_MARGIN).mean() >= OFF_SHARE and (rels < -1.0).mean() <= 0.05)


def is_static(pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts) < 10:
        return False
    lo, hi = np.percentile(pts, [10, 90], axis=0)
    return bool(np.hypot(*(hi - lo)) < STATIC_YD)


def keeper_score(kit, pads, prior):
    return WEIGHTS[0] * kit + WEIGHTS[1] * pads + WEIGHTS[2] * prior


def pick_keepers(cands, busy=None):
    """cands: iterable of (tid, end, score, frames). Best first; one goalkeeper per end per frame.

    A candidate whose frames are mostly taken loses the role. Otherwise only its clashing frames
    are hidden, so a short hand-over overlap does not cost a keeper."""
    busy = busy if busy is not None else defaultdict(set)
    kept, hidden = set(), set()
    for tid, end, score, frames in sorted(cands, key=lambda c: (-c[2], c[0])):
        frames = set(frames)
        clash = frames & busy[end]
        if len(clash) > 0.5 * len(frames):
            continue
        kept.add(tid)
        hidden |= {(f, tid) for f in clash}
        busy[end] |= frames
    return kept, hidden, busy


def load_kit_labels(obj):
    """Per-track kit labels from the kit classifier: {track id: 'A' | 'B' | 'umpire'} or a dict with
    'kit' and an optional 'umpire_label' and 'score'. From a kit change report only the team
    reassignments are read."""
    out = {}
    if obj is None:
        return out
    if isinstance(obj, dict) and isinstance(obj.get('changes'), list):
        # The residual outlier class of a kit change report is not a learned official kit.
        for ch in obj['changes']:
            if ch['new'] in TEAMS:
                out[int(ch['tid'])] = dict(kit=ch['new'], score=float(ch.get('residual') or 0))
        return out
    labels = obj.get('labels', obj) if isinstance(obj, dict) else obj
    for tid, v in labels.items():
        out[int(tid)] = dict(v) if isinstance(v, dict) else dict(kit=v)
    return out


def same_look(c1, c2, scale):
    d = np.sqrt((((c1 - c2) / scale) ** 2).sum(-1))
    d = d[np.isfinite(d)]
    return bool(len(d) and d.mean() <= SAME_LOOK)


def pool_rank(cands, tr):
    """Rank candidates of an end with no established keeper by closeness to that goal over time."""
    out = []
    for c in cands:
        x, y = tr[c[0]]['xy']
        d = math.hypot(min(abs(x), abs(PITCH_LEN - x)), y - GOAL_Y)
        out.append((c[2] * math.sqrt(len(c[3])) * math.exp(-d / 8.0), c))
    return out


def pct_rank(ref, v):
    if not np.isfinite(v) or not len(ref):
        return np.nan
    return float(np.searchsorted(ref, v) / len(ref))


def _nanmed(a):
    a = np.asarray(a, float)
    if a.ndim != 2:
        a = np.atleast_2d(a)
    out = np.full(a.shape[1], np.nan)
    srt = np.sort(np.where(np.isfinite(a), a, np.inf), axis=0)
    cnt = np.isfinite(a).sum(0)
    for j in range(a.shape[1]):
        n = int(cnt[j])
        if n:
            m = n // 2
            out[j] = srt[m, j] if n % 2 else (srt[m - 1, j] + srt[m, j]) / 2
    return out


def observe(frames, H, valid, rows, lines, line_ok, image_h=IMAGE_H):
    """Collect per-track geometry, sideline offsets and appearance samples."""
    info = {}
    need = defaultdict(list)
    order = np.argsort(rows[:, 1], kind='stable')
    rows = np.asarray(rows, float)[order]
    for i, f in enumerate(rows[:, 0].astype(int).tolist()):
        need[f].append(i)
    rt = rows[:, 1].astype(int).tolist()
    clean = np.zeros(len(rows), bool)
    cut = np.zeros(len(rows), bool)
    nH = len(H)
    okH = np.asarray(valid).tolist()
    proj_s, proj_f, proj_p = [], [], []
    get = info.get
    for fr in frames:
        fi = fr['win_frame']
        ln, bv = lines.get(fi), line_ok.get(fi)
        good = ln is not None and bv is not None and bv[0] >= 25 and bv[2] >= image_h * 2 / 3
        hv = fi < nH and okH[fi]
        boxes = []
        for t in fr['tracks']:
            tid = t['track_id']
            s = get(tid)
            if s is None:
                s = info[tid] = dict(roles=Counter(), all_roles=set(), frames=[], pts=[], pt_frames=[], rels=[])
            team = t.get('team')
            s['all_roles'].add(team)
            if not t.get('conf', 1) >= MIN_CONF or t.get('staff'):
                continue
            bb = t['bbox']
            boxes.append((tid, bb))
            s['roles'][team] += 1
            s['frames'].append(fi)
            if hv:
                proj_s.append(s); proj_f.append(fi); proj_p.append(((bb[0] + bb[2]) / 2.0, bb[3], 1.0))
            if good:
                h = max(1.0, bb[3] - bb[1])
                s['rels'].append((bb[3] - (ln[0] * (bb[0] + bb[2]) / 2 + ln[1])) / h)
        want = need.get(fi)
        if want is not None:
            by = dict(boxes)
            for i in want:
                tid = rt[i]
                b = by.get(tid)
                if b is None:
                    continue
                b0, b1, b2, b3 = b[0], b[1], b[2], b[3]
                h = b3 - b1
                cut[i] = b3 >= image_h - 4
                ok = not cut[i]
                if ok:
                    mx, my = -0.1 * h, 0.2 * h
                    for o, c in boxes:
                        if o != tid:
                            c0, c1, c2, c3 = c[0], c[1], c[2], c[3]
                            if ((b2 if b2 < c2 else c2) - (b0 if b0 > c0 else c0) > mx and
                                    (b3 if b3 < c3 else c3) - (b1 if b1 > c1 else c1) > my):
                                ok = False
                                break
                clean[i] = ok
    if proj_f:
        P = np.array(proj_p, float)
        Q = np.matmul(H[np.array(proj_f)], P[:, :, None])[:, :, 0]
        for s, fi, (x, y, w) in zip(proj_s, proj_f, Q.tolist()):
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(w) and not abs(w) < 1e-9:
                s['pts'].append((x / w, y / w))
                s['pt_frames'].append(fi)
    ids, starts = np.unique(rows[:, 1].astype(int), return_index=True)
    bounds = list(starts) + [len(rows)]
    for k, tid in enumerate(ids):
        s = info.get(int(tid))
        if s is None:
            continue
        a, b = bounds[k], bounds[k + 1]
        R = rows[a:b]
        X = R[:, 2:11].reshape(-1, 3, 3)
        c = clean[a:b]
        s['X'], s['xf'], s['n_clean'] = X, R[:, 0].astype(int), int(c.sum())
        s['col'] = track_kit(X[c] if c.sum() >= 3 else X, cut[a:b].mean() > 0.5)
        sil = _nanmed((R[c] if c.sum() >= 3 else R)[:, 16:18])
        s['hip'], s['leg'] = sil[0], sil[1]
        hl = R[:, 20][np.isfinite(R[:, 20])]
        s['head'] = float(np.percentile(hl, 25)) if len(hl) else np.nan
    return info


def end_teams(frames, H, valid, n=90):
    """Which team defends each end, from the kick-off; fixed for the whole clip."""
    xs = {'A': [], 'B': []}
    used = 0
    for fr in frames:
        if used >= n:
            break
        fi = fr['win_frame']
        if fi >= len(H) or not valid[fi]:
            continue
        used += 1
        for t in fr['tracks']:
            if t.get('team') in xs and visible(t):
                p = project(H, valid, fi, t['bbox'])
                if p:
                    xs[t['team']].append(p[0])
    if not xs['A'] or not xs['B']:
        return ('A', 'B')
    return ('A', 'B') if np.median(xs['A']) < np.median(xs['B']) else ('B', 'A')


def decide_roles(frames, drawn, H, valid, fps, rows, windows, scale, lines=None, line_ok=None, image_h=IMAGE_H, kit_labels=None, venue='away', kit_switch_frames=None):
    if venue not in ('home', 'away'):
        raise ValueError('venue must be home or away')
    kit_labels = kit_labels or {}
    lines, line_ok = lines or {}, line_ok or {}
    kits = Kits(windows, scale, fps)
    info = observe(frames, H, valid, rows, lines, line_ok, image_h)
    named = {tid for (fi, tid), v in drawn.items() if v is not None}
    tr = {}
    for tid, s in info.items():
        if not s['frames']:
            continue
        s['role'] = s['roles'].most_common(1)[0][0]
        s['named'] = tid in named
        if s['pts']:
            s['xy'] = tuple(_median0(np.asarray(s['pts'])))
            s['prior'] = position_prior(*s['xy'])
            s['end'] = end_of(s['xy'][0])
        else:
            s['xy'], s['prior'], s['end'] = None, 0.0, None
        s['off'] = off_pitch(s['rels'])
        if 'X' not in s or not np.isfinite(s['col']).any():
            s['kit'] = False
            tr[tid] = s
            continue
        s['kit'] = True
        s['C'] = kits.W[kits.indices([np.median(s['xf'])])[0]]
        tr[tid] = s

    ref = [s for s in tr.values() if s['kit'] and s['role'] in TEAMS and len(s['X']) >= 5 and not s['off']]
    if not ref:
        ref = [s for s in tr.values() if s['kit'] and s['role'] in TEAMS]
    heads = np.array([s['head'] for s in ref if np.isfinite(s['head'])])
    dark = np.percentile(heads, SHADOW_HEAD_PCT) if len(heads) else -np.inf
    hips = np.sort([s['hip'] for s in ref if np.isfinite(s['hip'])])
    legs = np.sort([s['leg'] for s in ref if np.isfinite(s['leg'])])
    for s in tr.values():
        if not s['kit']:
            continue
        sh = bool(np.isfinite(s['head']) and s['head'] < dark)
        s['shadowed'] = sh
        s['d'] = np.stack([kit_distances(s['col'], s['C'][j], scale, sh) for j in (0, 1)])
        s['mean'] = np.nanmean(s['d'], 1)
        s['near'] = TEAMS[int(np.nanargmin(s['mean']))]
        r = [v for v in (pct_rank(hips, s['hip']), pct_rank(legs, s['leg'])) if np.isfinite(v)]
        s['pads'] = float(np.mean(r)) if r else 0.0
    own = np.array([s['d'][TEAMS.index(s['role'])] for s in ref]).reshape(-1, 3)
    tol = np.array([max(PART_FLOOR, np.nanpercentile(own[:, j], PART_PCT)) if len(own) and np.isfinite(own[:, j]).any() else PART_FLOOR
                    for j in range(3)])
    own_mean = np.array([np.nanmean(d) for d in own]) if len(own) else np.array([1.0])
    base_mean = float(np.median(own_mean))
    mean_tol = max(PART_FLOOR * 0.75, float(np.percentile(own_mean, PART_PCT)))
    remove_at = max(residual_threshold([np.min(s['mean']) for s in ref]),
                    float(np.percentile([np.min(s['mean']) for s in ref], 98)) if ref else np.inf)
    for s in tr.values():
        if not s['kit']:
            continue
        s['match'] = any(matches_kit(s['d'][j], tol, mean_tol) for j in (0, 1))
        gap = float(np.min(s['mean'])) - base_mean
        s['kit_score'] = 0.0 if s['match'] else float(np.clip(gap / max(base_mean, 1e-6), 0, 1))

    roles, why = {}, {}
    # Off pitch first.
    for tid, s in tr.items():
        if not s['off'] or s['role'] not in ('A', 'B', 'umpire') and not is_gk(s['role']):
            continue
        if s['named'] and not ((s['kit'] and not s['match']) or is_static(s['pts'])):
            s['protected'] = True
            continue
        roles[tid], why[tid] = 'off_pitch', 'off pitch'

    def official(tid, s):
        """A kit classifier's official label, held back by a full outfield kit match."""
        return (kit_labels.get(tid, {}).get('kit') == 'umpire' and s['kit'] and s['role'] in TEAMS
                and len(s['all_roles']) == 1 and not s['match'])

    sides = end_teams(frames, H, valid)
    cands, promos = [], []
    for tid, s in tr.items():
        if tid in roles:
            continue
        if is_gk(s['role']):
            if not s['kit']:
                continue
            s['score'] = keeper_score(s['kit_score'], s['pads'], s['prior'])
            if not s['match'] and s['prior'] > 0 and s['score'] >= KEEP_MIN and len(s['X']) >= MIN_GK_SAMPLES:
                cands.append((tid, s['end'], s['score'], s['frames']))
        elif s['role'] in TEAMS and s['kit'] and len(s['all_roles']) == 1 and not s['off']:
            s['score'] = keeper_score(s['kit_score'], s['pads'], s['prior'])
            if not s['match'] and s['pads'] >= PADS_MIN and s['score'] >= PROMOTE_MIN and s['prior'] >= PROMOTE_PRIOR and s['n_clean'] >= MIN_SAMPLES \
                    and not s['named'] and not official(tid, s):
                promos.append((tid, s['end'], s['score'], s['frames']))
    # Without an established keeper at an end, the candidate closest to goal for longest anchors it.
    pool = list(cands)
    for end in (0, 1):
        est = [c for c in cands if c[1] == end and len(c[3]) >= fps]
        mine = [p for p in promos if p[1] == end]
        if sum(len(c[3]) for c in est) >= 10 * fps:
            anchors = est
        elif mine:
            anchors = [max(pool_rank(mine + est, tr), key=lambda z: z[0])[1]]
            pool = [c for c in pool if c[1] != end or same_look(tr[c[0]]['col'], tr[anchors[0][0]]['col'], scale)]
        else:
            anchors = []
        pool += [p for p in mine if any(same_look(tr[p[0]]['col'], tr[a[0]]['col'], scale) for a in anchors)]
    keepers, hidden, busy = pick_keepers(pool)
    for tid, s in tr.items():
        if tid in roles:
            continue
        if tid in keepers:
            if not is_gk(s['role']):
                roles[tid], why[tid] = 'gk', 'promoted keeper'
        elif is_gk(s['role']):
            near = kit_labels.get(tid, {}).get('kit')
            near = near if near in TEAMS else s.get('near')
            roles[tid] = near if s['kit'] and len(s['X']) >= MIN_GK_SAMPLES else 'non_player'
            why[tid] = ('outfield kit' if s.get('match') else 'keeper demoted')

    # Officials, best evidence first, at most two per frame.
    load = Counter()
    for fr in frames:
        for t in fr['tracks']:
            if t.get('team') == 'umpire' and roles.get(t['track_id']) != 'off_pitch':
                load[fr['win_frame']] += 1
    every = defaultdict(list)
    for fr in frames:
        for t in fr['tracks']:
            every[t['track_id']].append(fr['win_frame'])
    off_c = [tid for tid, s in tr.items() if tid not in roles and not s['off'] and official(tid, s)]
    off_c.sort(key=lambda tid: (-float(kit_labels[tid].get('score', 0) or 0), tid))
    for tid in off_c:
        if all(load[f] < MAX_UMPIRES for f in every[tid]):
            roles[tid], why[tid] = 'umpire', 'official kit'
            load.update(every[tid])
        else:
            roles[tid], why[tid] = 'non_player', 'extra official candidate'

    # At home the roster team wears its known kit, so its label never sits on the opposition kit.
    home_bad = []
    if venue == 'home':
        for tid, s in tr.items():
            if kit_labels.get(tid, {}).get('kit') == 'B' and s['all_roles'] == {'A'} and tid not in keepers:
                home_bad.append(tid)
                if tid not in roles and s['all_roles'] == {'A'}:
                    roles[tid], why[tid] = 'B', 'home team label on opposition kit'

    for tid, s in tr.items():
        if tid in roles or s['role'] not in TEAMS or not s['kit'] or s['match'] or s['named'] or s['off']:
            continue
        j = int(np.argmin(s['mean']))
        # A bulky figure near a goal is more likely a missed keeper than a non-player.
        if s['prior'] >= PROMOTE_PRIOR and s['pads'] >= PADS_MIN:
            continue
        if s['n_clean'] >= MIN_SAMPLES and (s['d'][j] > tol).sum() >= 2 and s['mean'][j] > remove_at:
            roles[tid], why[tid] = 'non_player', 'no full kit match'

    gk_side = {tid: sides[tr[tid]['end']] for tid in keepers}
    piece_gk = []
    if kit_switch_frames:
        piece_gk = keeper_pieces(tr, keepers, scale, kit_switch_frames, drawn, sides, busy, roles)
    # A kept goalkeeper drawn beyond its own 25-yard line is not shown there.
    hidden = set(hidden)
    for fr in frames:
        for t in fr['tracks']:
            tid = t['track_id']
            if tid in keepers and visible(t):
                p = project(H, valid, fr['win_frame'], t['bbox'])
                if p is None:
                    continue
                depth = p[0] if tr[tid]['end'] == 0 else PITCH_LEN - p[0]
                if depth > LEGAL_DEPTH:
                    hidden.add((fr['win_frame'], tid))
    report = dict(part_tolerance=[round(float(v), 3) for v in tol], home_kit_tracks=sorted(home_bad), venue=venue,
                  removal_threshold=round(float(remove_at), 3), head_dark=float(dark), ends=list(sides), mean_tolerance=round(mean_tol, 3),
                  hidden_gk_frames=len(hidden),
                  off_pitch_tracks=sorted(t for t, s in tr.items() if s['off']),
                  protected_named=sorted(t for t, s in tr.items() if s.get('protected')),
                  official_tracks=sorted(off_c), changes=[])
    if kit_switch_frames:
        report['keeper_pieces'] = piece_gk
    for tid in sorted(roles):
        s = tr[tid]
        report['changes'].append(dict(tid=int(tid), old=s['role'], new=roles[tid], why=why[tid], boxes=len(s['frames']),
                                      frame=int(s['frames'][len(s['frames']) // 2]), prior=round(s['prior'], 2),
                                      pads=round(float(s.get('pads', 0)), 2), score=round(float(s.get('score', 0)), 2),
                                      shadowed=bool(s.get('shadowed', False))))
    umpire_label = {tid: kit_labels[tid]['umpire_label'] for tid, r in roles.items()
                    if r == 'umpire' and kit_labels.get(tid, {}).get('umpire_label')}
    return dict(roles=roles, why=why, gk_side=gk_side, hidden=hidden, umpire_label=umpire_label, opposition_kit=sorted(home_bad), report=report, piece_gk=piece_gk)



def _mean_kit_distance(col, proto, scale):
    d = np.sqrt((((col - proto) / scale) ** 2).sum(-1))
    return float(np.nanmean(d)) if np.isfinite(d).any() else np.inf


def _mean_kit_distances(X, proto, scale):
    """_mean_kit_distance for every sample of X."""
    d = np.sqrt((((X - proto) / scale) ** 2).sum(-1))
    ok = np.isfinite(d)
    n = ok.sum(1)
    out = np.full(len(d), np.inf)
    for i in np.flatnonzero(n):
        out[i] = d[i][ok[i]].mean()
    return out


def _kit_pieces(labels, frames, n):
    """Split a track where the opposite kit label lasts n samples, the kit_switch_frames rule."""
    lab, prev = [], 'O'
    for x in labels:
        if x is None:
            lab.append(prev)
        else:
            lab.append(x)
            prev = x
    if not lab:
        return []
    cuts = [0]
    state = lab[0]
    i = 1
    # The opening run must also last n samples to count as its own kit.
    j = 0
    while j < len(lab) and lab[j] == state:
        j += 1
    if j < n and j < len(lab):
        k = j
        while k < len(lab) and lab[k] != state:
            k += 1
        if k - j >= n:
            state, i = lab[j], k
    while i < len(lab):
        if lab[i] != state:
            j = i
            while j < len(lab) and lab[j] != state:
                j += 1
            if j - i >= n:
                cuts.append(i)
                state = lab[i]
                i = j
                continue
        i += 1
    cuts.append(len(lab))
    out = []
    for a, b in zip(cuts, cuts[1:]):
        ks = sum(1 for x in lab[a:b] if x == 'K')
        out.append(dict(start=int(frames[a]), end=int(frames[b - 1]), kind='K' if ks >= (b - a) / 2 else 'O',
                        index=list(range(a, b))))
    return out


def keeper_pieces(tr, keepers, scale, n, drawn, sides, busy=None, roles=()):
    """Promote a keeper-kit piece of a track that switches kit, leaving the outfield piece alone.

    Each goal has one keeper at a time. Established keepers hold their frames; the remaining
    pieces are taken best keeper-kit match first, under the pick_keepers overlap rule."""
    protos = {}
    for end in (0, 1):
        ids = [t for t in keepers if tr[t].get('end') == end and tr[t].get('kit')]
        if ids:
            protos[end] = np.nanmedian(np.stack([tr[t]['col'] for t in ids]), 0)
    named = defaultdict(set)
    for (fi, tid), v in drawn.items():
        if v is not None:
            named[tid].add(fi)
    found = []
    for tid, s in tr.items():
        if not s.get('kit') or s.get('off') or s.get('end') not in protos or tid in keepers or tid in roles:
            continue
        if s['role'] not in TEAMS or len(s.get('all_roles', ())) != 1:
            continue
        if s.get('pads', 0) < PADS_MIN:
            continue
        proto = protos[s['end']]
        dks = _mean_kit_distances(s['X'], proto, scale)
        if not (dks <= SAME_LOOK).any():
            continue
        dts = np.minimum(_mean_kit_distances(s['X'], s['C'][0], scale), _mean_kit_distances(s['X'], s['C'][1], scale))
        labels, closer = [], []
        for dk, dteam in zip(dks.tolist(), dts.tolist()):
            seen = math.isfinite(dk)
            labels.append('K' if dk <= SAME_LOOK else ('O' if seen else None))
            closer.append(seen and dk < dteam)
        pieces = _kit_pieces(labels, s['xf'], n)
        if len({p['kind'] for p in pieces}) < 2:
            continue
        cols = []
        for p in pieces:
            cols.append(track_kit(s['X'][p['index']]) if p['index'] else None)
        for pi, p in enumerate(pieces):
            if p['kind'] != 'K':
                continue
            idx = p['index']
            if not idx:
                continue
            votes = sum(1 for i in idx if closer[i])
            if votes * 2 <= len(idx):
                continue
            contrast = False
            for qi, q in enumerate(pieces):
                if q['kind'] != 'O' or cols[pi] is None or cols[qi] is None:
                    continue
                if not same_look(cols[pi], cols[qi], scale):
                    contrast = True
                    break
            if not contrast:
                continue
            pts = [pt for f, pt in zip(s.get('pt_frames', s['frames']), s['pts']) if p['start'] <= f <= p['end']]
            if pts:
                xy = np.median(np.asarray(pts), 0)
                prior = position_prior(*xy)
                end = end_of(xy[0])
            else:
                prior, end = s['prior'], s['end']
            if prior < PROMOTE_PRIOR or end not in protos:
                continue
            if any(p['start'] <= f <= p['end'] for f in named[tid]):
                continue
            stop = p['end']
            if pi + 1 < len(pieces):
                stop = pieces[pi + 1]['start'] - 1
            else:
                stop = max(p['end'], int(s['frames'][-1]) if s['frames'] else p['end'])
            match = _mean_kit_distance(cols[pi], protos[end], scale)
            found.append(dict(tid=int(tid), start=p['start'], end=int(stop), pitch_end=int(end), side=sides[end],
                              prior=round(float(prior), 2), pads=round(float(s['pads']), 2), match=round(match, 3)))
    busy = busy if busy is not None else defaultdict(set)
    cands = [(i, f['pitch_end'], -f['match'], [x for x in tr[f['tid']]['frames'] if f['start'] <= x <= f['end']])
             for i, f in enumerate(found)]
    kept, clash, _ = pick_keepers(cands, busy)
    out = []
    for i in sorted(kept):
        f = found[i]
        f['skip'] = sorted(x for x, j in clash if j == i)
        out.append(f)
    return sorted(out, key=lambda f: (f['tid'], f['start']))


def piece_index(pieces):
    by = defaultdict(list)
    for p in pieces:
        by[p['tid']].append((p['start'], p['end'], p))
    return by


def piece_at(by, tid, fi):
    for a, b, p in by.get(tid, ()):
        if a <= fi <= b:
            return p
    return None


def apply_rules(D, T, L):
    """Apply a saved role lookup in place and return the updated drawn names and tracks."""
    roles, why, side = L['roles'], L['why'], L['gk_side']
    hidden = L.get('hidden', ())
    piece_gk = piece_index(L.get('piece_gk') or [])
    ulab = L.get('umpire_label', {})
    opp = set(L.get('opposition_kit', ()))
    venue_home = bool(opp)
    drawn = dict(D['drawn'])
    for fr in T['frames']:
        fi = fr['win_frame']
        seen = {}
        for t in fr['tracks']:
            tid = t['track_id']
            new = roles.get(tid)
            piece = piece_at(piece_gk, tid, fi) if tid in piece_gk else None
            if piece is not None:
                new = 'gk'
                t['gk_side'] = piece['side']
                if fi in piece.get('skip', ()):
                    t['rules_from_conf'] = t.get('conf', 1)
                    t['conf'] = 0.0
            if new is not None:
                t['rules_reason'] = 'keeper piece' if piece is not None else why[tid]
                t['rules_from'] = t.get('team')
                if new in ('off_pitch', 'non_player'):
                    if not t.get('staff'):
                        t['conf_before_staff'] = t.get('conf', 1)
                        t['team_before_staff'] = t.get('team')
                    t['conf'], t['staff'] = 0.0, True
                else:
                    t['team'] = new
                    if new == 'umpire':
                        t['kit_confirmed_umpire'] = True
                        if tid in ulab:
                            t['umpire_label'] = ulab[tid]
                if t.get('roster_confirmed') or t.get('confirmed_jersey'):
                    clear_name(t)
                if drawn.get((fi, tid)) is not None:
                    drawn[(fi, tid)] = None
            if tid in side:
                t['gk_side'] = side[tid]
                if (fi, tid) in hidden:
                    t['rules_from_conf'] = t.get('conf', 1)
                    t['conf'] = 0.0
            if venue_home and tid in opp and t.get('team') == 'B' and drawn.get((fi, tid)) is not None:
                drawn[(fi, tid)] = None
                clear_name(t)
            if visible(t) and t.get('team') in TEAMS:
                v = drawn.get((fi, tid))
                if v is not None:
                    seen.setdefault((t['team'], number_of(v)), []).append((t, v))
        for boxes in seen.values():
            if len(boxes) > 1:
                boxes.sort(key=lambda b: -SOURCE_RANK.get(b[1][1] if isinstance(b[1], tuple) else '', 1))
                for t, _ in boxes[1:]:
                    drawn[(fi, t['track_id'])] = None
                    clear_name(t)
    out = dict(D)
    out['drawn'] = drawn
    return out, T


def apply_drawn(D, drops):
    """Runtime drawn-name step: clear the names removed offline."""
    drawn = dict(D['drawn'])
    for k in drops:
        drawn[k] = None
    out = dict(D)
    out['drawn'] = drawn
    return out


def count_violations(frames, drawn, H, valid, off_tracks=(), official_tracks=(), ends=('A', 'B'), reduced=None,
                     venue='away', opposition_kit=()):
    reduced = reduced or {}
    off_tracks, official_tracks = set(off_tracks), set(official_tracks)
    opp = set(opposition_kit) if venue == 'home' else set()
    c = Counter()
    get = drawn.get
    n_gk = n_team = n_num = n_name = n_ump = 0
    lim_a, lim_b = MAX_PLAYERS - reduced.get('A', 0), MAX_PLAYERS - reduced.get('B', 0)
    for fr in frames:
        fi = fr['win_frame']
        gk = None
        na = nb = umps = 0
        nums, names = {}, {}
        for t in fr['tracks']:
            if not t.get('conf', 1) >= MIN_CONF or t.get('staff'):
                continue
            role, tid = t.get('team'), t['track_id']
            if role == 'A' or role == 'B':
                if role == 'A':
                    na += 1
                else:
                    nb += 1
                if tid in off_tracks:
                    c['off_pitch_players'] += 1
                if tid in official_tracks:
                    c['umpire_as_player'] += 1
                v = get((fi, tid))
                n = None if v is None else number_of(v)
                if tid in opp and (role == 'A' or n is not None):
                    c['home_kit'] += 1
                if n is not None:
                    k = (role, n)
                    m = nums.get(k, 0) + 1
                    nums[k] = m
                    if m == 2:
                        n_num += 1
                    rp = t.get('roster_profile')
                    name = rp.get('player_name') if rp else None
                    if name:
                        m = names.get(name, 0) + 1
                        names[name] = m
                        if m == 2:
                            n_name += 1
            elif role == 'umpire':
                umps += 1
            elif role in GK_SET:
                if gk is None:
                    gk = {}
                p = project(H, valid, fi, t['bbox'])
                side = t.get('gk_side')
                if p is not None:
                    e = end_of(p[0])
                    gk[e] = gk.get(e, 0) + 1
                    side = side or ends[e]
                if side == 'A':
                    na += 1
                elif side == 'B':
                    nb += 1
                if tid in off_tracks:
                    c['off_pitch_players'] += 1
        if gk:
            for v in gk.values():
                n_gk += v > 1
        n_team += (na > lim_a) + (nb > lim_b)
        n_ump += umps > MAX_UMPIRES
    c['gk_per_end'], c['players_per_team'], c['unique_numbers'], c['unique_names'], c['umpires'] = n_gk, n_team, n_num, n_name, n_ump
    keys = ('gk_per_end', 'players_per_team', 'unique_numbers', 'unique_names', 'umpire_as_player', 'umpires', 'off_pitch_players', 'home_kit')
    return {k: int(c[k]) for k in keys}


def umpire_half_report(frames, H, valid, umpire_halves=None):
    """Soft check: each labelled umpire mostly covers one half. Umpire halves maps label to end."""
    xs = defaultdict(list)
    for fr in frames[::5]:
        for t in fr.get('tracks', []):
            if t.get('team') == 'umpire' and t.get('umpire_label') and visible(t):
                p = project(H, valid, fr['win_frame'], t['bbox'])
                if p is not None:
                    xs[t['umpire_label']].append(p[0])
    seen = {k: end_of(float(np.median(v))) for k, v in xs.items()}
    if umpire_halves:
        bad = sorted(k for k, e in seen.items() if k in umpire_halves and umpire_halves[k] != e)
    else:
        bad = sorted(seen) if len(seen) == 2 and len(set(seen.values())) == 1 else []
    return dict(majority_half=seen, wrong_half=bad)


def rules_constraints(tracks, drawn, H, valid, off_tracks=(), official_tracks=(), ends=('A', 'B'),
                      venue='away', opposition_kit=(), umpire_halves=None):
    """QA check of the count rules. Excess players over 11 is a warning; the others fail."""
    rule = ('FAIL on more than 1 goalkeeper per end, a repeated number per team, a repeated name, '
            'an official drawn as a player, more than 2 umpires, an off-pitch person drawn as a player, '
            'or at home the roster team or its names on the opposition kit; '
            'more than 11 per team is reported')
    frames = (tracks or {}).get('frames') if isinstance(tracks, dict) else None
    if not frames:
        return dict(status='FAIL', reason='tracks missing', rule=rule)
    if H is None or valid is None or not len(H) or not np.any(valid):
        return dict(status='FAIL', reason='homography missing', rule=rule)
    if drawn is None:
        return dict(status='FAIL', reason='drawn names missing', rule=rule)
    teams = {t.get('team') for fr in frames for t in fr.get('tracks', []) if t.get('conf', 1) >= MIN_CONF and not t.get('staff')}
    if None in teams or not teams & set(TEAMS):
        return dict(status='FAIL', reason='team labels missing', rule=rule)
    v = count_violations(frames, drawn, H, valid, off_tracks, official_tracks, ends, venue=venue, opposition_kit=opposition_kit)
    halves = umpire_half_report(frames, H, valid, umpire_halves)
    bad = {k: n for k, n in v.items() if n and k != 'players_per_team'}
    return dict(status='FAIL' if bad else 'PASS', violations=v,
                warning=f"{v['players_per_team']} team-frames over {MAX_PLAYERS} players" if v['players_per_team'] else None,
                umpire_halves=halves,
                reason=', '.join(f'{k} {n}' for k, n in bad.items()) or None, rule=rule)


def _load_lines(path):
    if not path or not os.path.exists(path):
        return {}
    return {int(k): v for k, v in json.load(open(path)).items()}


def runtime(argv):
    """rules_layer.py --runtime ROOT LOOKUP DRAWN_IN DRAWN_OUT --run-dir DIR [--tracks TRACKS_PKL]"""
    ap = argparse.ArgumentParser()
    ap.add_argument('root'); ap.add_argument('lookup'); ap.add_argument('drawn_in'); ap.add_argument('drawn_out')
    ap.add_argument('--tracks'); ap.add_argument('--run-dir', required=True)
    a = ap.parse_args(argv)
    sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.abspath(a.root)]
    import safe_output as wg
    wg.set_run_dir(a.run_dir)
    L = pickle.load(open(a.lookup, 'rb'))
    D = pickle.load(open(a.drawn_in, 'rb'))
    if a.tracks:
        with open(a.tracks, 'rb') as f:
            T = pickle.load(f)
        out, _ = apply_rules(D, T, L)
    else:
        out = apply_drawn(D, L['drops'])
    wg.dump_pickle(out, os.path.join(a.run_dir, a.drawn_out))


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root')
    for k in ('tracks', 'drawn', 'features', 'model', 'bands', 'homography'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--lines')
    ap.add_argument('--line-checks')
    ap.add_argument('--kit-labels', help='per-track labels from the kit classifier')
    ap.add_argument('--venue', choices=('home', 'away'), required=True)
    ap.add_argument('--game-config', help='per-game config with kit_switch_frames')
    ap.add_argument('--name', default='rules')
    return ap.parse_args(argv)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == '--runtime':
        return runtime(argv[1:])
    a = parse(argv)
    sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.abspath(a.root)]
    import safe_output as wg
    # The track graph is large; cyclic GC only rescans it during this short stage.
    gc_on = gc.isenabled()
    gc.disable()
    try:
        _run(a, wg)
    finally:
        if gc_on:
            gc.enable()


def compute(a, T, D):
    """Run the rules layer on loaded tracks and drawn names; returns (drawn, tracks, lookup, report)."""
    z = np.load(a.homography)
    H, valid, fps = z['H_img_to_pitch_yd'].astype(float), z['valid_mask'], float(z['fps'])
    scale = learned_scale(np.load(a.bands)['rows'][:, 4:13].astype(float).reshape(-1, 3, 3))
    windows = as_float(json.load(open(a.model))['windows'])
    n_switch = None
    if a.game_config:
        cfg = json.load(open(a.game_config))
        n_switch = cfg.get('kit_switch_frames')
        if isinstance(n_switch, bool) or not isinstance(n_switch, int) or n_switch < 1:
            raise ValueError('kit_switch_frames must be a positive integer in the game config')
    L = decide_roles(T['frames'], D['drawn'], H, valid, fps, np.load(a.features)['rows'], windows, scale,
                     _load_lines(a.lines), _load_lines(a.line_checks),
                     kit_labels=load_kit_labels(json.load(open(a.kit_labels))) if a.kit_labels else {}, venue=a.venue,
                     kit_switch_frames=n_switch)
    rep = L['report']
    off = [t for t in rep['off_pitch_tracks'] if t not in rep['protected_named']]
    q = dict(off_tracks=off, official_tracks=rep['official_tracks'], ends=tuple(rep['ends']),
             venue=a.venue, opposition_kit=rep['home_kit_tracks'])
    rep['before'] = rules_constraints(T, D['drawn'], H, valid, **q)
    before_named = {k for k, v in D['drawn'].items() if v is not None}
    D2, T2 = apply_rules(D, T, L)
    L['drops'] = sorted(k for k in before_named if D2['drawn'].get(k) is None)
    rep['after'] = rules_constraints(T2, D2['drawn'], H, valid, **q)
    lookup = {k: L[k] for k in ('roles', 'why', 'gk_side', 'hidden', 'umpire_label', 'opposition_kit', 'drops', 'piece_gk')}
    return D2, T2, lookup, rep


def _run(a, wg):
    T = json.load(open(a.tracks))
    D = pickle.load(open(a.drawn, 'rb'))
    D2, T2, lookup, rep = compute(a, T, D)
    run = wg.new_run_dir(os.path.abspath(a.root), 'rules_layer')
    wg.set_run_dir(run)
    # json.dumps uses the C encoder and writes the same bytes as json.dump.
    with wg.guarded_open(wg.out_path(f'tracks_local_{a.name}.json'), 'w') as f:
        f.write(json.dumps(T2))
    wg.dump_pickle(D2, wg.out_path(f'{a.name}_drawn.pkl'))
    wg.dump_pickle(lookup, wg.out_path(f'{a.name}_lookup.pkl'))
    wg.dump_json(rep, wg.out_path('rules_report.json'), indent=1)
    print(run)
    print(json.dumps({k: rep[k]['violations'] for k in ('before', 'after')}))


if __name__ == '__main__':
    main()
