"""Per-game team assignment seeded by the opening halves and refreshed over time.
Offline pass; the identity stage only reads the saved track-piece lookup.
Usage: seeded_team_assignment.py ROOT OFFLINE_DIR [--roster PATH] [--run-dir DIR]
"""
import os, sys, json, pickle
import numpy as np
import cv2

# Reference colours only translate the roster's known kit colour; no game or opponent is encoded here.
NAMED_RGB = {
    'blue': (30, 70, 190), 'navy': (20, 30, 100), 'navy blue': (20, 30, 100),
    'light blue': (100, 170, 230), 'red': (200, 30, 35), 'maroon': (120, 25, 35),
    'green': (30, 140, 60), 'yellow': (230, 210, 40), 'orange': (235, 120, 25),
    'purple': (120, 50, 150), 'pink': (230, 120, 170), 'white': (235, 235, 235),
    'black': (30, 30, 30), 'grey': (128, 128, 128), 'gray': (128, 128, 128),
    'teal': (20, 140, 140), 'brown': (120, 75, 40),
}
PARTS = ('shirt', 'shorts', 'socks')
OPENING_SECONDS = 3.0
HALFWAY_YD = 50.0

def colour_lab(value):
    if not isinstance(value, str):
        return None
    v = value.strip().lower()
    rgb = NAMED_RGB.get(v)
    if rgb is None and v.startswith('#') and len(v) == 7:
        try:
            rgb = tuple(int(v[i:i + 2], 16) for i in (1, 3, 5))
        except ValueError:
            return None
    if rgb is None:
        return None
    lab = cv2.cvtColor(np.array([[rgb]], np.uint8), cv2.COLOR_RGB2LAB)[0, 0].astype(float)
    return np.array([lab[0], lab[1] - 128.0, lab[2] - 128.0])

def median(X):
    X = np.asarray(X, float).reshape(-1, 3, 3)
    out = np.full((3, 3), np.nan)
    for j in range(3):
        ok = np.isfinite(X[:, j]).all(axis=1)
        if ok.any():
            out[j] = np.median(X[ok, j], axis=0)
    return out

def distance(X, C):
    """Mean Lab distance over the body regions present in both the sample and the cluster."""
    X = np.asarray(X, float).reshape(-1, 1, 3, 3)
    C = np.asarray(C, float).reshape(1, -1, 3, 3)
    d = np.sqrt(np.sum((X - C) ** 2, axis=3))
    ok = np.isfinite(d)
    n = ok.sum(axis=2)
    return np.where(n > 0, np.where(ok, d, 0).sum(axis=2) / np.maximum(n, 1), np.inf)

def learned_scale(X):
    """Standardise each Lab channel using this game, as in the v6.16d offline clusters."""
    scale = np.ones((3, 3))
    S = X[::5]
    for j in range(3):
        ok = np.isfinite(S[:, j]).all(axis=1)
        if ok.any():
            sd = S[ok, j].std(axis=0)
            scale[j] = np.where(sd > 1e-6, sd, 1.0)
    return scale

def weighted_distance(X, C, scale):
    """Give more weight to the body regions that best separate the two learned kits."""
    X = np.asarray(X, float).reshape(-1, 1, 3, 3)
    C = np.asarray(C, float).reshape(1, 2, 3, 3)
    d = np.sqrt(np.sum(((X - C) / scale) ** 2, axis=3))
    sep = np.sqrt(np.sum(((C[:, 0] - C[:, 1]) / scale) ** 2, axis=2))
    w = np.where(np.isfinite(sep), sep ** 2, 0.0)[:, None, :]
    w = np.where(np.isfinite(d), w, 0.0)
    total = w.sum(axis=2)
    return np.where(total > 0, (np.where(np.isfinite(d), d, 0.0) * w).sum(axis=2) / np.maximum(total, 1e-9), np.inf)

def per_player(X, tids):
    out = []
    ids = []
    for tid in np.unique(tids):
        out.append(median(X[tids == tid]))
        ids.append(int(tid))
    return np.asarray(out, float).reshape(-1, 3, 3), ids

def whole_game(X, tids):
    # Deterministic clustering without spatial assumptions.
    step = max(1, len(X) // 6000)
    S = X[::step]
    if len(S) < 4:
        raise ValueError('too few colour samples')
    flat = S.reshape(len(S), -1)
    fill = np.zeros(flat.shape[1])
    for j in range(flat.shape[1]):
        ok = np.isfinite(flat[:, j])
        fill[j] = np.median(flat[ok, j]) if ok.any() else 0
    F = np.where(np.isfinite(flat), flat, fill)
    a = np.median(F, axis=0)
    # Use the two extremes along the main colour variation, then refine.
    _, _, vt = np.linalg.svd(F - a, full_matrices=False)
    proj = (F - a) @ vt[0]
    C = np.array([median(S[proj <= np.percentile(proj, 25)]), median(S[proj >= np.percentile(proj, 75)])])
    for _ in range(15):
        lab = distance(S, C).argmin(axis=1)
        N = np.array([median(S[lab == j]) if (lab == j).any() else C[j] for j in range(2)])
        N = np.where(np.isfinite(N), N, C)
        if np.nanmax(np.abs(N - C)) < 0.1:
            C = N
            break
        C = N
    return C

def seed(X, fi, tids, tracks, H, valid, fps):
    end = int(round(OPENING_SECONDS * fps))
    report = dict(frame_range=[0, end - 1], frames_used=0, players=[0, 0])
    if H is None:
        report['reason'] = 'no homography'
        return None, report
    halves = np.full(len(X), -1, int)
    used = set()
    for i in np.flatnonzero(fi < end):
        f = int(fi[i]); tid = int(tids[i])
        t = tracks.get((f, tid))
        if t is None or f >= len(H) or not valid[f]:
            continue
        x1, y1, x2, y2 = t['bbox']
        v = np.asarray(H[f], float) @ np.array([(x1 + x2) / 2.0, y2, 1.0])
        if not np.isfinite(v).all() or abs(v[2]) < 1e-9:
            continue
        x, y = v[0] / v[2], v[1] / v[2]
        if not (-5 <= x <= 105 and -15 <= y <= 68):
            continue
        halves[i] = 0 if x < HALFWAY_YD else 1
        used.add(f)
    report['frames_used'] = len(used)
    if used:
        report['actual_frames'] = [min(used), max(used)]
    samples = []
    for h in range(2):
        m = halves == h
        P, ids = per_player(X[m], tids[m])
        samples.append(P)
        report['players'][h] = len(ids)
        report['players_left' if h == 0 else 'players_right'] = ids
    if min(report['players']) < 2 or len(used) < max(1, int(fps / 2)):
        report['reason'] = 'opening does not show enough players in both halves'
        return None, report
    C = np.array([median(P) for P in samples])
    sep = float(distance(C[:1], C[1:])[0, 0])
    correct = total = 0
    for h in range(2):
        lab = distance(samples[h], C).argmin(axis=1)
        correct += int((lab == h).sum()); total += len(lab)
    report['separation_lab'] = round(sep, 2) if np.isfinite(sep) else None
    report['half_agreement'] = round(correct / total, 3)
    if not np.isfinite(sep) or sep < 20 or correct / total < 0.75:
        report['reason'] = 'opening halves do not separate into two distinct kits'
        return None, report
    return C, report

def fallback_model(path):
    m = json.load(open(path))
    C = np.full((2, 3, 3), np.nan)
    for ti, team in enumerate(['A', 'B']):
        for pj, key in [(0, 'shirt'), (2, 'sock')]:
            p = m[key]
            k = p['team'].index(team)
            C[ti, pj] = np.array(p['centres'][k]) * np.array(p['sd']) + np.array(p['mu'])
    return C

def choose_home(C, known):
    ref = colour_lab(known)
    if ref is not None:
        d = [float(np.linalg.norm(C[j, 0] - ref)) for j in range(2)]
        j = int(np.argmin(d))
        other = d[1 - j]
        if np.isfinite(d).all() and d[j] < other:
            return j, dict(method='roster kit_color', kit_color=known,
                           distance_to_cluster_shirts=[round(x, 2) for x in d])
    # Existing v6.16d method: the darker shirt cluster is team A.
    return int(np.argmin(C[:, 0, 0])), dict(method='existing darker-shirt cluster', kit_color=known)

def clean_json(x):
    if isinstance(x, np.ndarray):
        return clean_json(x.tolist())
    if isinstance(x, dict):
        return {k: clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_json(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 3) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x

def lab_hex(lab):
    if not np.isfinite(lab).all():
        return None
    a = np.clip(np.array([lab[0], lab[1] + 128, lab[2] + 128]), 0, 255).astype(np.uint8)
    r = cv2.cvtColor(a.reshape(1, 1, 3), cv2.COLOR_LAB2RGB)[0, 0]
    return '#%02x%02x%02x' % tuple(int(v) for v in r)

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'configs')


def kit_prior(game, path=None):
    """Per-game team A kit colour from configs/kit_priors.local.json (gitignored) or FHT_KIT_PRIORS.
    The committed example is documentation only and is not applied."""
    path = path or os.environ.get('FHT_KIT_PRIORS') or os.path.join(CONFIG_DIR, 'kit_priors.local.json')
    if not os.path.isfile(path):
        return None
    with open(path, encoding='utf-8') as f:
        games = json.load(f).get('games') or {}
    return (games.get(game) or {}).get('kit_color')


def build(root, offline_dir, roster_path=None, band_rows=None):
    manifest_dir = offline_dir
    candidates = sorted(f[:-len('_bands.npz')] for f in os.listdir(manifest_dir) if f.endswith('_bands.npz'))
    if len(candidates) != 1:
        raise ValueError('expected one colour cache in ' + manifest_dir)
    short = candidates[0]
    gate = offline_dir
    R = np.load(os.path.join(gate, short + '_bands.npz'))['rows'] if band_rows is None else band_rows
    fi = R[:, 0].astype(int); tids = R[:, 1].astype(int)
    X = R[:, 4:13].reshape(-1, 3, 3)
    scale = learned_scale(X)
    T = json.load(open(os.path.join(root, 'v5/tracks_cleaned_v5.json')))['frames']
    hp = os.path.join(root, '_pipeline/pitch_H.npz')
    if os.path.exists(hp):
        z = np.load(hp)
        H, valid, fps = z['H_img_to_pitch_yd'], z['valid_mask'], float(z['fps'])
    else:
        H, valid, fps = None, None, 29.97002997002997
    end = int(round(OPENING_SECONDS * fps))
    tracks = {(f['win_frame'], t['track_id']): t for f in T if f['win_frame'] < end for t in f['tracks']}

    C, report = seed(X, fi, tids, tracks, H, valid, fps)
    report['fallback'] = None
    prior = kit_prior(short)
    if prior is not None:
        known, known_source = prior, 'kit priors kit_color'
    else:
        known = json.load(open(roster_path or os.path.join(root, '_pipeline/home_roster.json'))).get('kit_color')
        known_source = 'roster kit_color'
    fixture_path = os.path.join(root, '_pipeline/fixture.json')
    if colour_lab(known) is None and os.path.exists(fixture_path):
        fixture = json.load(open(fixture_path))
        known = fixture.get('home_kit_color') or fixture.get('kit_color')
        if known:
            known_source = 'fixture kit_color'
    if C is None:
        try:
            C = whole_game(X, tids)
            sep = float(distance(C[:1], C[1:])[0, 0])
            if not np.isfinite(sep) or sep < 20 or not np.isfinite(C[:, 0]).all():
                raise ValueError('whole-game clusters do not separate')
            report['fallback'] = 'whole-game clustering'
        except (ValueError, np.linalg.LinAlgError):
            C = fallback_model(os.path.join(gate, short + '_cluster_model.json'))
            report['fallback'] = 'v6.16d offline clusters'
    if report['fallback'] == 'v6.16d offline clusters' and colour_lab(known) is None:
        home = 0; why = dict(method='v6.16d offline clusters', kit_color=known)
    else:
        home, why = choose_home(C, known)
    if why['method'] == 'roster kit_color':
        why['method'] = known_source
    C = C[[home, 1 - home]].copy()
    report['known_colour_choice_swapped_clusters'] = bool(home != 0)
    report['clusters'] = {
        team: {part: dict(lab=clean_json(C[j, k]), hex=lab_hex(C[j, k])) for k, part in enumerate(PARTS)}
        for j, team in enumerate(['A', 'B'])}
    report['home_cluster'] = 'A'
    report['home_reason'] = why
    report['initial_halves_to_team'] = (['A', 'B'] if home == 0 else ['B', 'A']) if report['fallback'] is None else None

    # Refresh forward in time. Only appearance is used after the opening, never pitch position.
    step = max(1, int(round(10 * fps)))
    radius = int(round(30 * fps))
    starts = list(range(0, max(1, len(T)), step))
    windows = []
    current = C.copy()
    for s in starts:
        ix = np.flatnonzero((fi >= s - radius) & (fi < s + step + radius)) if s > 0 else np.flatnonzero(fi < step + radius)
        ix = ix[::3]
        if len(ix):
            dist = weighted_distance(X[ix], current, scale)
            lab = dist.argmin(axis=1)
            with np.errstate(invalid='ignore'):
                margin = np.abs(dist[:, 0] - dist[:, 1])
            updated = current.copy()
            for j in range(2):
                m = (lab == j) & (margin >= 0.1)
                if m.sum() >= 10:
                    new = median(X[ix[m]])
                    updated[j] = np.where(np.isfinite(new), 0.5 * current[j] + 0.5 * new, current[j])
            # Reject an update that collapses the two kits into each other.
            if distance(updated[:1], updated[1:])[0, 0] >= 15:
                current = updated
        windows.append(current.copy())

    row_of = {(int(f), int(t)): i for i, (f, t) in enumerate(zip(fi, tids))}
    # The renderer and QA require one team for each displayed track ID.
    # Names remain scoped to their individual track pieces.
    groups = {}
    for f in T:
        frame = f['win_frame']
        for t in f['tracks']:
            tid = t['track_id']; team = t.get('team')
            if team not in ('A', 'B') or t.get('staff'):
                continue
            groups.setdefault(int(tid), []).append((frame, tid, team))

    assignments = []
    changes = {'A>B': 0, 'B>A': 0}
    changed_tracks = {'A>B': set(), 'B>A': set()}
    for key, boxes in groups.items():
        ix = [row_of[(f, t)] for f, t, _ in boxes if (f, t) in row_of]
        team = None
        if ix:
            m = median(X[ix])
            center = int(np.median([f for f, _, _ in boxes]))
            CW = windows[min(center // step, len(windows) - 1)]
            d = weighted_distance(m, CW, scale)[0]
            if np.isfinite(d).all() and d[0] != d[1]:
                team = 'A' if d[0] < d[1] else 'B'
        assignments.append(dict(tid=boxes[0][1], frames=[b[0] for b in boxes], team=team))
        for f, t, old in boxes:
            if team is not None and team != old:
                k = old + '>' + team
                changes[k] += 1
                changed_tracks[k].add(t)
    report['distance'] = 'per-game standardised Lab, weighted by learned separation of each body region'
    report['rolling'] = dict(step_seconds=10, window_seconds=60, windows=len(windows))
    report['flips'] = {k: dict(boxes=changes[k], tracks=len(changed_tracks[k])) for k in changes}
    return dict(report=clean_json(report), assignments=assignments, windows=clean_json(np.array(windows)))

def apply_teams(tracks, assignments):
    """Apply precomputed team assignments to rendered tracks; remove names from changed boxes."""
    lookup = {(int(a['tid']), int(f)): a['team'] for a in assignments for f in a['frames']}
    counts = {'A>B': 0, 'B>A': 0}
    changed = {'A>B': set(), 'B>A': set()}
    removed = []
    for f in tracks['frames']:
        fi = f['win_frame']
        for t in f['tracks']:
            old = t.get('team')
            if old not in ('A', 'B') or t.get('staff'):
                continue
            new = lookup.get((int(t['track_id']), int(fi)))
            if new is None or new == old:
                continue
            k = old + '>' + new
            counts[k] += 1
            changed[k].add(t['track_id'])
            if t.get('roster_confirmed'):
                removed.append((fi, t['track_id'], t.get('confirmed_jersey')))
            t['team'] = new
            t['roster_confirmed'] = False
            t.pop('confirmed_jersey', None)
            t.pop('roster_profile', None)
    return dict(flips={k: dict(boxes=counts[k], tracks=len(changed[k])) for k in counts},
                removed_named_boxes=len(removed)), removed

def main():
    import argparse
    root = os.path.abspath(sys.argv[1])
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import safe_output as wg
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root')
    ap.add_argument('offline_dir', help='folder containing the saved colour cache and offline kit clusters')
    ap.add_argument('--roster')
    wg.add_cli_args(ap)
    a = ap.parse_args()
    d = wg.begin_run(root, 'v6_18_team_model')
    out = build(root, os.path.abspath(a.offline_dir), a.roster)
    with wg.guarded_open(os.path.join(d, 'team_assignment.pkl'), 'wb') as f:
        pickle.dump(out['assignments'], f)
    wg.dump_json(dict(report=out['report'], windows=out['windows']), os.path.join(d, 'team_model.json'), indent=1)
    print(json.dumps(out['report'], indent=1))
    print(d)

if __name__ == '__main__':
    main()
