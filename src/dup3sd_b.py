"""Duplicate-box carry: carry a team A name onto a heavily overlapping duplicate box.
Usage: dup3sd_b.py ROOT GAME OUT_PKL [DRAWN_IN]
Input paths come from configs/dup3sd_b.local.json (see dup3sd_b_config.py)."""
import pickle, json, math, os, sys
from collections import defaultdict, Counter
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dup3sd_b_config as dcfg
import safe_output as wg

ROOT = sys.argv[1]; G = sys.argv[2]; OUT = sys.argv[3]
P = dcfg.input_paths(dcfg.load_config(), ROOT, G)
BASE_DRAWN = sys.argv[4] if len(sys.argv) > 4 else P['base_drawn']
CONF_MIN = 0.30
IOM_HEAVY = 0.50
IOU_HEAVY = 0.35
PITCH_M = 3.0
SUSTAIN = 3
NEAR_M = 3.0
MAX_CARRY = 75          # frames after the last overlap evidence
LOOSE_IOM = 0.35
LOOSE_PITCH = 3.5
CONT_GAP = 10           # max missing frames inside the duplicate while carrying
SPEED_MPS = 8.0
FPS = 29.97
READ_CF = 0.80
READ_STRONG = 0.95

D = pickle.load(open(BASE_DRAWN, 'rb'))
drawn = dict(D['drawn'])
base = dict(D['drawn'])
arr = np.load(P['boxes'])
pitch = {(int(r[0]), int(r[1])): (float(r[2]), float(r[3])) for r in arr}
T = json.load(open(P['tracks']))
box = {}; frames_of = defaultdict(list); in_frame = defaultdict(list)
for f in T['frames']:
    fi = f['win_frame']
    for t in f['tracks']:
        if t.get('staff'):
            continue
        box[(fi, t['track_id'])] = t
        frames_of[t['track_id']].append(fi)
        in_frame[fi].append(t['track_id'])
reads = pickle.load(open(P['reads'], 'rb'))

cuts = defaultdict(list)
for s in D.get('split_log') or []:
    for c in s.get('cuts') or []:
        if c.get('reason') == 'appearance':
            cuts[s['tid']].append(int(c['frame']))

def lab(d, k):
    v = d.get(k)
    return None if v is None else str(v[0] if isinstance(v, tuple) else v)

def team(fi, tid):
    t = box.get((fi, tid))
    return None if t is None else t.get('team')

def conf(fi, tid):
    t = box.get((fi, tid))
    return 0.0 if t is None else float(t.get('conf', 1))

def visible(fi, tid):
    t = box.get((fi, tid))
    return t is not None and t.get('conf', 1) >= CONF_MIN

def overlap(a, b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    i=max(0,x2-x1)*max(0,y2-y1)
    aa=(a[2]-a[0])*(a[3]-a[1]); bb=(b[2]-b[0])*(b[3]-b[1])
    u=aa+bb-i
    iou = i/u if u else 0
    iom = i/min(aa,bb) if min(aa,bb) else 0
    return iou, iom

def pdist(fi, a, b):
    p = pitch.get((fi, a)); q = pitch.get((fi, b))
    if p is None or q is None:
        return None
    return math.hypot(p[0]-q[0], p[1]-q[1])

def heavy(fi, a, b):
    ba = box.get((fi, a)); bb = box.get((fi, b))
    if ba is None or bb is None:
        return False
    iou, iom = overlap(ba['bbox'], bb['bbox'])
    if not (iom >= IOM_HEAVY or iou >= IOU_HEAVY):
        return False
    d = pdist(fi, a, b)
    if d is None or d > PITCH_M:
        return False
    return True

# evidence frames per (named source tid, unnamed candidate tid, name)
evidence = defaultdict(list)
for fi, tids in in_frame.items():
    named = []
    unnamed = []
    for tid in tids:
        if team(fi, tid) != 'A':
            continue
        nm = lab(base, (fi, tid))
        if nm is not None:
            named.append((tid, nm))
        else:
            unnamed.append(tid)
    for src, nm in named:
        for c in unnamed:
            if heavy(fi, src, c):
                evidence[(src, c, nm)].append(fi)

# reject candidate if it has sustained evidence for two different names
names_of_cand = defaultdict(set)
for (src, c, nm), fs in evidence.items():
    if len(fs) >= SUSTAIN:
        names_of_cand[c].add(nm)


# kit per piece, same clustering as the v6.16d lookup gate
R = np.load(P['bands'])['rows']
m = json.load(open(P['cluster_model']))
def team_lab(X, part):
    mu=np.array(part['mu']); sd=np.array(part['sd']); C=np.array(part['centres']); tc=np.array(part['team'])
    ok=~np.isnan(X).any(axis=1)
    out=np.full(len(X), None, dtype=object)
    if ok.any():
        Z=(X[ok]-mu)/sd; d=((Z[:,None,:]-C[None])**2).sum(2); out[ok]=tc[d.argmin(1)]
    return out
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

def sock_of(tid, fi):
    p = piece_of.get((tid, fi))
    if p is None:
        return None
    return kit.get(p, (None, None))[1]

accepted = []
rejected = []
for (src, c, nm), fs in sorted(evidence.items()):
    fs = sorted(fs)
    rec = dict(src=src, cand=c, num=nm, evidence=len(fs), first=fs[0], last=fs[-1])
    if len(fs) < SUSTAIN:
        rec['why'] = 'overlap not sustained'
        rejected.append(rec)
        continue
    if len(names_of_cand[c]) > 1:
        rec['why'] = 'candidate overlaps different names'
        rejected.append(rec)
        continue
    # other unnamed team A box near the candidate on evidence frames
    other_hits = 0
    for fi in fs:
        q = pitch.get((fi, c))
        if q is None:
            continue
        for tid in in_frame[fi]:
            if tid in (c, src) or team(fi, tid) != 'A':
                continue
            if lab(base, (fi, tid)) is not None:
                continue
            if not visible(fi, tid):
                continue
            # another unnamed box is an alternative duplicate only if it overlaps this candidate
            if not heavy(fi, c, tid):
                continue
            other_hits += 1
            break
    if other_hits >= SUSTAIN:
        rec['why'] = f'other unnamed team A box nearby on {other_hits} evidence frames'
        rejected.append(rec)
        continue
    # sock disagrees with the named source: the overlapping box is not the same kit
    cand_socks = [sock_of(c, fi) for fi in fs]
    src_socks = [sock_of(src, fi) for fi in fs]
    if cand_socks.count('B') >= SUSTAIN and src_socks.count('A') >= 1 and cand_socks.count('A') < SUSTAIN:
        rec['why'] = 'candidate sock reads as the other team'
        rejected.append(rec)
        continue
    rec['other_hits'] = other_hits
    accepted.append(rec)

def conflict_reads(tid, frames, nm):
    cnt = Counter()
    strong_other = []
    for f in frames:
        for txt, cf in reads.get((tid, f), ()):
            txt = str(txt)
            if not txt.isdigit():
                continue
            if txt == nm or txt in nm or nm in txt:
                continue
            if cf >= READ_STRONG:
                strong_other.append((f, txt, cf))
            if cf >= READ_CF:
                cnt[txt] += 1
    if strong_other:
        return f'strong conflicting read {strong_other[:3]}'
    if cnt and cnt.most_common(1)[0][1] >= 2:
        return f'conflicting reads {dict(cnt)}'
    return None

suppressed = set()
added = []
pair_log = []
for rec in accepted:
    src, c, nm = rec['src'], rec['cand'], rec['num']
    ev = set(evidence[(src, c, nm)])
    # walk candidate frames from first evidence onward
    fs = [f for f in frames_of[c] if f >= rec['first']]
    last_ev = None
    prev_f = None
    prev_p = None
    named_frames = []
    stop = None
    for f in fs:
        if f in ev:
            last_ev = f
        if last_ev is None:
            continue
        if team(f, c) != 'A':
            stop = (f, 'team change')
            break
        if any(last_ev < cut <= f for cut in cuts.get(c, ())):
            stop = (f, 'appearance split')
            break
        if prev_f is not None and f - prev_f > CONT_GAP:
            # continuity broken; can resume only on new overlap evidence
            if f not in ev:
                prev_f = f
                prev_p = pitch.get((f, c))
                continue
        if f - last_ev > MAX_CARRY:
            if f not in ev:
                prev_f = f
                continue
        # pitch continuity while carrying without current overlap
        p = pitch.get((f, c))
        if f not in ev and prev_p is not None and p is not None and prev_f is not None:
            dt = max(1, f - prev_f) / FPS
            allow = max(PITCH_M, SPEED_MPS * dt)
            if math.hypot(p[0]-prev_p[0], p[1]-prev_p[1]) > allow:
                stop = (f, 'pitch jump')
                break
        # if source is visible and present but not overlapping, they have separated
        src_here = (f, src) in box
        if src_here and visible(f, src) and f not in ev and lab(base, (f, src)) == nm:
            # separated while both visible: do not carry
            prev_f = f
            prev_p = p
            continue
        # do not paint a carried name while that name is already visible on another box
        name_elsewhere = False
        for tid in in_frame.get(f, ()):
            if tid == c:
                continue
            if visible(f, tid) and lab(base, (f, tid)) == nm:
                name_elsewhere = True
                break
        if name_elsewhere and f not in ev:
            prev_f = f
            prev_p = p
            continue
        why = conflict_reads(c, [f], nm)
        if why:
            stop = (f, why)
            break
        existing = lab(drawn, (f, c))
        if existing is not None and existing != nm:
            stop = (f, f'already named {existing}')
            break
        if existing is None:
            drawn[(f, c)] = (nm, 'dup_box')
            named_frames.append(f)
        # suppress lower-confidence duplicate when both visible and overlapping
        if f in ev and visible(f, c) and visible(f, src):
            if conf(f, c) < conf(f, src):
                suppressed.add((f, c))
            else:
                suppressed.add((f, src))
        prev_f = f
        prev_p = p
    rec['named_frames'] = len(named_frames)
    rec['named_span'] = [named_frames[0], named_frames[-1]] if named_frames else None
    rec['stop'] = stop
    pair_log.append(rec)
    added.extend((f, c) for f in named_frames)

# displayed labels: suppressed boxes are not drawn
display = dict(drawn)
for k in suppressed:
    display[k] = None

pass
print(G, 'accepted pairs', len(accepted), 'rejected', len(rejected))
print('boxes named', len(added), 'tracks named', len({c for _, c in added}), 'suppressed boxes', len(suppressed))
for rec in pair_log:
    print('PAIR', json.dumps(rec))


def loose(fi, a, b):
    ba = box.get((fi, a)); bb = box.get((fi, b))
    if ba is None or bb is None:
        return False
    iou, iom = overlap(ba['bbox'], bb['bbox'])
    if not (iom >= LOOSE_IOM or iou >= 0.25):
        return False
    d = pdist(fi, a, b)
    if d is None:
        return iom >= 0.50
    if d <= PITCH_M:
        return True
    return d <= LOOSE_PITCH and iom >= 0.60

# For accepted pairs, suppress the lower-confidence box on frames where the pair still overlaps,
# including weaker overlap after the pair is established. If the named source is hidden and the
# duplicate is visible, the duplicate keeps the name.
pair_frames = defaultdict(list)
for rec in pair_log:
    pair_frames[(rec['src'], rec['cand'], rec['num'])].append(rec)

for rec in pair_log:
    src, c, nm = rec['src'], rec['cand'], rec['num']
    for f in frames_of[c]:
        if f < rec['first']:
            continue
        if (f, src) not in box:
            continue
        if not (heavy(f, src, c) or loose(f, src, c)):
            continue
        if team(f, c) != 'A' or team(f, src) != 'A':
            continue
        # name the visible duplicate if the named source is not visible
        if visible(f, c) and not visible(f, src) and lab(drawn, (f, c)) is None and lab(base, (f, src)) == nm:
            drawn[(f, c)] = (nm, 'dup_box')
        if visible(f, c) and visible(f, src):
            if conf(f, c) < conf(f, src):
                suppressed.add((f, c))
            else:
                suppressed.add((f, src))
                if lab(drawn, (f, c)) is None and lab(base, (f, src)) == nm:
                    drawn[(f, c)] = (nm, 'dup_box')

# one visible name per player: if two visible boxes show the same name and overlap, hide the lower confidence one
by_frame = defaultdict(list)
for (fi, tid), v in drawn.items():
    if v is None:
        continue
    if not visible(fi, tid) or team(fi, tid) != 'A':
        continue
    by_frame[fi].append(tid)
for fi, tids in by_frame.items():
    for i in range(len(tids)):
        for j in range(i+1, len(tids)):
            a, b = tids[i], tids[j]
            if (fi, a) in suppressed or (fi, b) in suppressed:
                continue
            if lab(drawn, (fi, a)) != lab(drawn, (fi, b)):
                continue
            if not (heavy(fi, a, b) or loose(fi, a, b)):
                continue
            if conf(fi, a) < conf(fi, b):
                suppressed.add((fi, a))
            else:
                suppressed.add((fi, b))

display = dict(drawn)
for k in suppressed:
    display[k] = None

added2 = [k for k,v in drawn.items() if v != base.get(k) and v is not None and isinstance(v, tuple) and v[1]=='dup_box']
pickle.dump({'drawn': drawn, 'display': display, 'suppressed': sorted(suppressed), 'pairs': pair_log, 'rejected': rejected}, wg.guarded_open(OUT, 'wb'))
print('FINAL boxes named', len(added2), 'tracks named', len({k[1] for k in added2}), 'suppressed', len(suppressed))
