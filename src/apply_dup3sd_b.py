"""dup3sd_b: dup3 duplicate-box carry plus confidence-weighted single-digit spacing,
then one name per frame, and no carried player name on a GK-class box.
Usage: apply_dup3sd_b.py ROOT GAME DUP_PKL OUT_PKL BASE_PKL
Input paths, keeper track ids and single-digit roster numbers come from dup3sd_b_config.py."""
import json, os, pickle, sys
from collections import defaultdict, Counter
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dup3sd_b_config as dcfg
import safe_output as wg

ROOT, G, DUP, OUT = sys.argv[1:5]
BASE = sys.argv[5]
CFG = dcfg.load_config()
P = dcfg.input_paths(CFG, ROOT, G)
KEEPER = dcfg.keeper_ids(CFG, G)

def lab(v):
    return None if v is None else str(v[0] if isinstance(v, tuple) else v)

def src_of(v):
    return v[1] if isinstance(v, tuple) and len(v) > 1 else None

from single_digit_width import FALLBACK_DIGITS, STRONG_CF, FALLBACK_MIN_STRONG, FallbackKit, choose, choose_fallback, choose_piece

def team_lab(X, part):
    mu = np.array(part['mu']); sd = np.array(part['sd']); C = np.array(part['centres']); tc = np.array(part['team'])
    ok = ~np.isnan(X).any(axis=1)
    out = np.full(len(X), None, dtype=object)
    if ok.any():
        Z = (X[ok] - mu) / sd
        dd = ((Z[:, None, :] - C[None]) ** 2).sum(2)
        out[ok] = tc[dd.argmin(1)]
    return out

D = pickle.load(open(BASE, 'rb'))
base = D['drawn']
dup = pickle.load(open(DUP, 'rb'))
drawn = dict(dup['display'])
suppressed = set(tuple(x) for x in dup['suppressed'])

T = json.load(open(P['tracks']))
conf = {}; team = {}
for f in T['frames']:
    fi = f['win_frame']
    for t in f['tracks']:
        conf[(fi, t['track_id'])] = float(t.get('conf', 1))
        team[(fi, t['track_id'])] = t.get('team')

def visible(fi, tid):
    if (fi, tid) in suppressed:
        return False
    c = conf.get((fi, tid))
    if c is None or c < 0.30:
        return False
    if team.get((fi, tid)) in ('staff',):
        return False
    return True

# kit per v6.19 piece
R = np.load(P['bands'])['rows']
m = json.load(open(P['cluster_model']))
piece_of = D['piece_of']
pr = defaultdict(list)
for i, (fi, tid) in enumerate(R[:, :2].astype(int).tolist()):
    p = piece_of.get((tid, fi))
    if p is not None:
        pr[p].append(i)
class PieceKit:
    """Kit of a piece, measured only for the pieces that are asked about."""
    def __init__(self, rows):
        self.rows = rows
        self.done = {}

    def get(self, p, default=None):
        k = self.done.get(p)
        if k is None:
            idx = self.rows.get(p)
            if idx is None:
                return default
            X = R[idx]
            up = np.nanmedian(X[:, 4:7], axis=0)
            sock = np.nanmedian(X[:, 10:13], axis=0)
            k = self.done[p] = (team_lab(up.reshape(1, 3), m['shirt'])[0], team_lab(sock.reshape(1, 3), m['sock'])[0])
        return k
kit = PieceKit(pr)

# geometry keyed by tid+frame, then grouped onto this base's pieces
Grows = json.load(open(P['digit_geometry']))
extra_path = P['extra_digit_geometry']
extra = json.load(open(extra_path)) if os.path.exists(extra_path) else {'rows': []}
by_piece = defaultdict(list)
for r in list(Grows) + list(extra.get('rows') or []):
    p = piece_of.get((int(r['tid']), int(r['frame'])))
    if p is not None:
        by_piece[p].append(r)

# Fallback inputs are built only when an original check leaves a piece unnamed.
boxes = None
track_reads = defaultdict(list)

def fallback_rows(p, rows):
    global boxes
    if len(rows) < FALLBACK_MIN_STRONG:
        return rows
    # Avoid loading fallback inputs unless some digit has enough strong reads.
    strong = Counter()
    for r in rows:
        d = str(r['digit'])
        if d in FALLBACK_DIGITS and float(r['cf']) >= STRONG_CF:
            strong[d] += 1
    if not strong or max(strong.values()) < FALLBACK_MIN_STRONG:
        return []
    if boxes is None:
        wanted = defaultdict(set)
        for rs in by_piece.values():
            for r in rs:
                wanted[int(r['frame'])].add(int(r['tid']))
        boxes = {}
        get = wanted.get
        for f in T['frames']:
            ids = get(f['win_frame'])
            if ids is not None:
                fi = f['win_frame']
                for t in f['tracks']:
                    tid = t['track_id']
                    if tid in ids:
                        boxes[(fi, tid)] = t['bbox']
        reads_for_conflict = pickle.load(open(f'{ROOT}/v6_9/work/digit_reads.pkl', 'rb'))
        for (tid, fi), rr in reads_for_conflict.items():
            for txt, cf in rr:
                txt = str(txt)
                if len(txt) >= 2:
                    track_reads[int(tid)].append((txt, float(cf)))
    out = []
    for r in rows:
        gm = r.get('geom')
        bb = boxes.get((int(r['frame']), int(r['tid'])))
        if gm is not None and bb is not None:
            gm = dict(gm)
            gm['box_w'] = bb[2] - bb[0]
            gm['box_h'] = bb[3] - bb[1]
            r = dict(r, geom=gm)
        out.append(r)
    by_piece[p] = out
    return out

byf = defaultdict(set)
for (fi, tid), v in drawn.items():
    n = lab(v)
    if n is not None and visible(fi, tid):
        byf[fi].add(n)

digit_log = []
fallback_kit = None
for p, rows in by_piece.items():
    s = D['pieces'][p]
    digit = choose(rows)
    fallback = digit is None
    if fallback:
        rows = fallback_rows(p, rows)
        digit = choose_fallback(rows, track_reads.get(int(s['tid']), ()))
    if digit is None:
        continue
    labels = {lab(drawn.get((fi, s['tid']))) for fi in s['frames']}
    rec = dict(piece=p, tid=s['tid'], start=s['start'], end=s['end'], digit=digit, kit=[None if x is None else str(x) for x in kit.get(p, (None, None))])
    if labels - {None}:
        rec['why'] = 'piece already has a name'
        digit_log.append(rec)
        continue
    if kit.get(p) != ('A', 'A'):
        rec['why'] = 'kit not shirt A and sock A'
        digit_log.append(rec)
        continue
    if fallback:
        if fallback_kit is None:
            fallback_kit = FallbackKit(R, team, base)
        idx = pr.get(p, [])
        if not fallback_kit.allows(R[idx, 4:13]):
            rec['why'] = 'fallback kit contrast matches opposition'
            digit_log.append(rec)
            continue
    nset = 0
    clash = 0
    for fi in s['frames']:
        key = (fi, s['tid'])
        if lab(drawn.get(key)) is not None:
            continue
        if digit in byf[fi]:
            clash += 1
            continue
        if team.get(key) == 'gk':
            continue
        if fallback and (not visible(fi, s['tid']) or team.get(key) not in (None, 'A')):
            continue
        drawn[key] = (digit, 'single_digit_weighted')
        if visible(fi, s['tid']):
            byf[fi].add(digit)
        nset += 1
    rec['why'] = 'named'
    rec['frames_named'] = nset
    rec['clash'] = clash
    digit_log.append(rec)

reads = pickle.load(open(P['reads'], 'rb'))

def clean_support(tid, num, fi, window=45):
    score = 0.0
    n = 0
    for (t, f), rr in reads.items():
        if t != tid or abs(f - fi) > window:
            continue
        for txt, cf in rr:
            if str(txt) == str(num) and float(cf) >= 0.80:
                score += float(cf)
                n += 1
    return (n, score)

# GK-class: team gk, or a keeper track id listed for this game in the dup3sd_b config.
gk_removed = []
for key, v in list(drawn.items()):
    if src_of(v) != 'dup_box':
        continue
    fi, tid = key
    is_gk = team.get(key) == 'gk'
    if tid in KEEPER:
        is_gk = True
    if is_gk:
        drawn[key] = None
        gk_removed.append((fi, tid, lab(v)))

# one drawn name per frame: drop carried or spacing names that repeat a name
# already drawn on another visible box. If several added names compete, keep
# the box with stronger clean reads.
dropped = []
frames = set(fi for fi, tid in drawn)
by_frame = defaultdict(list)
for key in drawn:
    by_frame[key[0]].append(key)
for fi in frames:
    groups = defaultdict(list)
    for key in by_frame[fi]:
        tid = key[1]
        n = lab(drawn.get(key))
        if n is None or not visible(fi, tid):
            continue
        groups[n].append(tid)
    for n, tids in groups.items():
        if len(tids) < 2:
            continue
        base_holders = [tid for tid in tids if lab(base.get((fi, tid))) == n and src_of(drawn.get((fi, tid))) not in ('dup_box', 'single_digit_weighted')]
        added = [tid for tid in tids if src_of(drawn.get((fi, tid))) in ('dup_box', 'single_digit_weighted')]
        if base_holders:
            for tid in added:
                dropped.append(dict(frame=fi, tid=tid, num=n, why='name already drawn on another box', kept=base_holders))
                drawn[(fi, tid)] = None
            continue
        if len(added) < 2:
            # both names are base names; do not rewrite the base
            continue
        ranked = sorted(added, key=lambda tid: (clean_support(tid, n, fi), conf.get((fi, tid), 0)), reverse=True)
        keep = ranked[0]
        for tid in ranked[1:]:
            dropped.append(dict(frame=fi, tid=tid, num=n, why='weaker clean reads', kept=[keep]))
            drawn[(fi, tid)] = None

# recount visible duplicate names
left = 0
by_frame = defaultdict(list)
for key in drawn:
    by_frame[key[0]].append(key)
for fi in frames:
    groups = defaultdict(int)
    for key in by_frame[fi]:
        tid = key[1]
        n = lab(drawn.get(key))
        if n is None or not visible(fi, tid):
            continue
        if team.get((fi, tid)) != 'A':
            continue
        groups[n] += 1
    if any(c > 1 for c in groups.values()):
        left += 1

payload = dict(drawn=drawn, suppressed=sorted(suppressed), digit_log=digit_log, dropped=dropped, gk_removed=gk_removed, duplicate_frames_left=left)
pickle.dump(payload, wg.guarded_open(OUT, 'wb'))
print(G, 'digit named pieces', sum(1 for r in digit_log if r.get('why') == 'named'), 'dropped dup frames', len({d['frame'] for d in dropped}), 'dropped boxes', len(dropped), 'gk removed', len(gk_removed), 'dup frames left', left)
for r in digit_log:
    if r.get('why') == 'named':
        print(' DIGIT', r)
