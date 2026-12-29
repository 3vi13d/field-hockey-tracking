"""Rules of the game constraint layer applied after naming.

Roles are decided once per track so labels do not flip inside a track. The offline stage writes a
lookup that apply_rules applies to the drawn names and tracks. rules_constraints is the matching
QA check for the count rules.
"""
import argparse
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
    return team in GK_TAGS


def number_of(v):
    return None if v is None else str(v[0] if isinstance(v, (tuple, list)) else v)


def project(H, valid, fi, bb):
    if fi >= len(H) or not valid[fi]:
        return None
    p = H[fi] @ np.array([(bb[0] + bb[2]) / 2.0, bb[3], 1.0])
    if not np.isfinite(p).all() or abs(p[2]) < 1e-9:
        return None
    return float(p[0] / p[2]), float(p[1] / p[2])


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


def track_kit(X, cut_bottom=False):
    col = np.full((3, 3), np.nan)
    for j in range(3):
        ok = np.isfinite(X[:, j]).all(1)
        if ok.sum() >= 2 and ok.mean() >= 0.2:
            col[j] = np.median(X[ok, j], 0)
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
    out = np.full(a.shape[1], np.nan)
    for j in range(a.shape[1]):
        v = a[:, j][np.isfinite(a[:, j])]
        if len(v):
            out[j] = np.median(v)
    return out


def observe(frames, H, valid, rows, lines, line_ok, image_h=IMAGE_H):
    """Collect per-track geometry, sideline offsets and appearance samples."""
    info = {}
    need = defaultdict(list)
    order = np.argsort(rows[:, 1], kind='stable')
    rows = np.asarray(rows, float)[order]
    for i, f in enumerate(rows[:, 0].astype(int)):
        need[f].append(i)
    clean = np.zeros(len(rows), bool)
    cut = np.zeros(len(rows), bool)
    for fr in frames:
        fi = fr['win_frame']
        ln, bv = lines.get(fi), line_ok.get(fi)
        good = ln is not None and bv is not None and bv[0] >= 25 and bv[2] >= image_h * 2 / 3
        for t in fr['tracks']:
            s = info.get(t['track_id'])
            if s is None:
                s = info[t['track_id']] = dict(roles=Counter(), all_roles=set(), frames=[], pts=[], rels=[])
            s['all_roles'].add(t.get('team'))
            if not visible(t):
                continue
            bb = t['bbox']
            s['roles'][t.get('team')] += 1
            s['frames'].append(fi)
            p = project(H, valid, fi, bb)
            if p is not None:
                s['pts'].append(p)
            if good:
                h = max(1.0, bb[3] - bb[1])
                s['rels'].append((bb[3] - (ln[0] * (bb[0] + bb[2]) / 2 + ln[1])) / h)
        if fi in need:
            boxes = [(t['track_id'], t['bbox']) for t in fr['tracks'] if visible(t)]
            by = dict(boxes)
            for i in need[fi]:
                tid = int(rows[i, 1])
                b = by.get(tid)
                if b is None:
                    continue
                h = b[3] - b[1]
                cut[i] = b[3] >= image_h - 4
                clean[i] = not cut[i] and not any(
                    o != tid and min(b[2], c[2]) - max(b[0], c[0]) > -0.1 * h and min(b[3], c[3]) - max(b[1], c[1]) > 0.2 * h
                    for o, c in boxes)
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
        sil = _nanmed(R[c] if c.sum() >= 3 else R)
        s['hip'], s['leg'] = sil[16], sil[17]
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


def decide_roles(frames, drawn, H, valid, fps, rows, windows, scale, lines=None, line_ok=None, image_h=IMAGE_H, kit_labels=None, venue='away'):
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
            s['xy'] = tuple(np.median(np.asarray(s['pts']), 0))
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
    keepers, hidden, _ = pick_keepers(pool)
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
    for tid in sorted(roles):
        s = tr[tid]
        report['changes'].append(dict(tid=int(tid), old=s['role'], new=roles[tid], why=why[tid], boxes=len(s['frames']),
                                      frame=int(s['frames'][len(s['frames']) // 2]), prior=round(s['prior'], 2),
                                      pads=round(float(s.get('pads', 0)), 2), score=round(float(s.get('score', 0)), 2),
                                      shadowed=bool(s.get('shadowed', False))))
    umpire_label = {tid: kit_labels[tid]['umpire_label'] for tid, r in roles.items()
                    if r == 'umpire' and kit_labels.get(tid, {}).get('umpire_label')}
    return dict(roles=roles, why=why, gk_side=gk_side, hidden=hidden, umpire_label=umpire_label, opposition_kit=sorted(home_bad), report=report)


def apply_rules(D, T, L):
    """Apply a saved role lookup in place and return the updated drawn names and tracks."""
    roles, why, side = L['roles'], L['why'], L['gk_side']
    hidden = L.get('hidden', ())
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
            if new is not None:
                t['rules_reason'] = why[tid]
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
    for fr in frames:
        fi = fr['win_frame']
        gk, team, umps = Counter(), Counter(), 0
        nums, names = Counter(), Counter()
        for t in fr['tracks']:
            if not visible(t):
                continue
            role, tid = t.get('team'), t['track_id']
            if role == 'umpire':
                umps += 1
                continue
            if is_gk(role):
                p = project(H, valid, fi, t['bbox'])
                side = t.get('gk_side')
                if p is not None:
                    gk[end_of(p[0])] += 1
                    side = side or ends[end_of(p[0])]
                if side in TEAMS:
                    team[side] += 1
                c['off_pitch_players'] += tid in off_tracks
            elif role in TEAMS:
                team[role] += 1
                c['off_pitch_players'] += tid in off_tracks
                c['umpire_as_player'] += tid in official_tracks
                n = number_of(drawn.get((fi, tid)))
                c['home_kit'] += tid in opp and (role == 'A' or n is not None)
                if n is not None:
                    nums[(role, n)] += 1
                    name = (t.get('roster_profile') or {}).get('player_name')
                    if name:
                        names[name] += 1
        c['gk_per_end'] += sum(v > 1 for v in gk.values())
        c['players_per_team'] += sum(team[s] > MAX_PLAYERS - reduced.get(s, 0) for s in TEAMS)
        c['unique_numbers'] += sum(v > 1 for v in nums.values())
        c['unique_names'] += sum(v > 1 for v in names.values())
        c['umpires'] += umps > MAX_UMPIRES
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
    drawn_boxes = [t for fr in frames for t in fr.get('tracks', []) if visible(t)]
    if not drawn_boxes or any(t.get('team') is None for t in drawn_boxes) or not any(t.get('team') in TEAMS for t in drawn_boxes):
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
    """rules_layer.py --runtime LOOKUP DRAWN_IN DRAWN_OUT --run-dir DIR [--tracks IN OUT_ROOT]"""
    ap = argparse.ArgumentParser()
    ap.add_argument('root'); ap.add_argument('lookup'); ap.add_argument('drawn_in'); ap.add_argument('drawn_out')
    ap.add_argument('--tracks'); ap.add_argument('--run-dir', required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.abspath(a.root))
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


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == '--runtime':
        return runtime(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root')
    for k in ('tracks', 'drawn', 'features', 'model', 'bands', 'homography'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--lines')
    ap.add_argument('--line-checks')
    ap.add_argument('--kit-labels', help='per-track labels from the kit classifier')
    ap.add_argument('--venue', choices=('home', 'away'), required=True)
    ap.add_argument('--name', default='rules')
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.abspath(a.root))
    import safe_output as wg
    T = json.load(open(a.tracks))
    D = pickle.load(open(a.drawn, 'rb'))
    z = np.load(a.homography)
    H, valid, fps = z['H_img_to_pitch_yd'].astype(float), z['valid_mask'], float(z['fps'])
    scale = learned_scale(np.load(a.bands)['rows'][:, 4:13].astype(float).reshape(-1, 3, 3))
    windows = as_float(json.load(open(a.model))['windows'])
    L = decide_roles(T['frames'], D['drawn'], H, valid, fps, np.load(a.features)['rows'], windows, scale,
                     _load_lines(a.lines), _load_lines(a.line_checks),
                     kit_labels=load_kit_labels(json.load(open(a.kit_labels))) if a.kit_labels else {}, venue=a.venue)
    rep = L['report']
    off = [t for t in rep['off_pitch_tracks'] if t not in rep['protected_named']]
    q = dict(off_tracks=off, official_tracks=rep['official_tracks'], ends=tuple(rep['ends']),
             venue=a.venue, opposition_kit=rep['home_kit_tracks'])
    rep['before'] = rules_constraints(T, D['drawn'], H, valid, **q)
    before_named = {k for k, v in D['drawn'].items() if v is not None}
    D2, T2 = apply_rules(D, T, L)
    L['drops'] = sorted(k for k in before_named if D2['drawn'].get(k) is None)
    rep['after'] = rules_constraints(T2, D2['drawn'], H, valid, **q)
    run = wg.new_run_dir(os.path.abspath(a.root), 'rules_layer')
    wg.set_run_dir(run)
    wg.dump_json(T2, wg.out_path(f'tracks_local_{a.name}.json'))
    wg.dump_pickle(D2, wg.out_path(f'{a.name}_drawn.pkl'))
    wg.dump_pickle({k: L[k] for k in ('roles', 'why', 'gk_side', 'hidden', 'umpire_label', 'opposition_kit', 'drops')}, wg.out_path(f'{a.name}_lookup.pkl'))
    wg.dump_json(rep, wg.out_path('rules_report.json'), indent=1)
    print(run)
    print(json.dumps({k: rep[k]['violations'] for k in ('before', 'after')}))


if __name__ == '__main__':
    main()
