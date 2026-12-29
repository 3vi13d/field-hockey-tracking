"""v6.18b learned-kit torso splitting, asymmetric team changes and officials."""
import os, sys, json, pickle, time, copy, subprocess
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import seeded_team_assignment as tm

GATE = 'offline_kit_gate'

def med(a, axis=0):
    a = np.asarray(a, float)
    out_shape = a.shape[:axis] + a.shape[axis+1:] if a.ndim else ()
    if a.ndim == 1:
        v = a[np.isfinite(a)]
        return float(np.median(v)) if len(v) else np.nan
    b = np.moveaxis(a, axis, 0).reshape(a.shape[axis], -1)
    out = np.full(b.shape[1], np.nan)
    for j in range(b.shape[1]):
        v = b[:, j][np.isfinite(b[:, j])]
        if len(v):
            out[j] = np.median(v)
    return out.reshape(out_shape)

def fast_median(a):
    """Median down axis 0, returning nan for columns with no finite values."""
    a = np.asarray(a, float)
    return np.ma.median(np.ma.masked_invalid(a), axis=0).filled(np.nan)

def combined(S):
    S = np.asarray(S, float)
    ok = np.isfinite(S)
    n = ok.sum(axis=-1)
    return np.where(n > 0, np.where(ok, S, 0).sum(axis=-1) / np.maximum(n, 1), np.nan)

class Kits:
    def __init__(self, windows, scale, fps):
        self.W = np.asarray(windows, float)
        self.scale = np.asarray(scale, float)
        self.step = max(1, int(round(10 * fps)))

    def indices(self, frames):
        return np.clip(np.asarray(frames, int) // self.step, 0, len(self.W)-1)

    def scores(self, X, frames):
        C = self.W[self.indices(frames)]
        A, B = C[:, 0], C[:, 1]
        v = (B-A)/self.scale
        z = (X-A)/self.scale
        den = np.sum(v*v, axis=2)
        with np.errstate(invalid='ignore', divide='ignore'):
            p = np.sum(z*v, axis=2) / np.where(den > 1e-9, den, np.nan)
        return np.clip(1-2*p[:, [0, 2]], -2, 2)

    def residuals(self, X, frames):
        C = self.W[self.indices(frames)]
        A, B = C[:, 0]/self.scale, C[:, 1]/self.scale
        Z = X/self.scale
        v = B-A
        z = Z-A
        den = np.sum(v*v, axis=2)
        with np.errstate(invalid='ignore', divide='ignore'):
            p = np.sum(z*v, axis=2) / np.where(den > 1e-9, den, np.nan)
        p = np.clip(np.where(np.isfinite(p), p, 0), 0, 1)
        d2 = np.sum((z-p[:, :, None]*v)**2, axis=2)
        # A fallback model without shorts still uses the regions both clusters define.
        return np.sqrt(combined(d2))

def longest(mask, frames):
    best = cur = 0
    prev = None
    for ok, f in zip(mask, frames):
        if not ok:
            cur = 0
        elif cur and prev is not None and f-prev <= 15:
            cur += 1
        else:
            cur = 1
        best = max(best, cur)
        prev = f
    return best

def decide(old, S, frames, votes):
    """Shared asymmetric decision for upstream split sides and displayed tracks."""
    if old not in ('A', 'B') or len(S) == 0:
        return old
    a = (S[:, 0] >= .30) & (S[:, 1] >= .30)
    if old == 'B':
        m = fast_median(S)
        if m[0] >= .30 and m[1] >= .30 and a.mean() >= .60 and longest(a, frames) >= 5:
            total = sum(votes.values())
            contrary = (total >= 5 and votes.get('B', 0)/total >= 2/3)
            return 'B' if contrary else 'A'
        return 'B'
    c = combined(S)
    b = c <= -.10
    v = c[np.isfinite(c)]
    if len(v) and np.median(v) <= -.10 and b.mean() >= .50 and longest(b, frames) >= 3:
        return 'B'
    return 'A'

def residual_threshold(values):
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if not len(v):
        return float('inf')
    m = float(np.median(v))
    mad = float(np.median(np.abs(v-m)))
    return m + 3*1.4826*mad

def is_official(res, threshold):
    v = np.asarray(res, float)
    if len(v) < 3:
        return False
    finite = v[np.isfinite(v)]
    return bool(len(finite) >= 3 and np.median(finite) > threshold and np.mean(v > threshold) >= .60)

def bbox_key(bb):
    return tuple(round(float(x), 1) for x in bb)

def pitch(H, valid, f, bb):
    if f >= len(H) or not valid[f]:
        return None
    v = np.asarray(H[f], float) @ np.array([(bb[0]+bb[2])/2., bb[3], 1.])
    if not np.isfinite(v).all() or abs(v[2]) < 1e-9:
        return None
    return float(v[0]/v[2]), float(v[1]/v[2])

def near_goal(points):
    if not points:
        return False
    x, y = np.median(np.asarray(points), axis=0)
    return bool((x <= 18 or x >= 82) and -5 <= y <= 65)

class Data:
    def __init__(self, root, g, leg_path=None, offline_dir=GATE, roster_path='_pipeline/home_roster.json'):
        self.root = Path(root); self.g = g
        r = self.root
        R = np.load(Path(r)/offline_dir/(g+'_bands.npz'))['rows']
        self.legs = None
        if leg_path is not None:
            from kit_legs import apply_leg_cache
            R, self.legs = apply_leg_cache(R, leg_path)
        self.R = R
        self.X = R[:, 4:13].astype(float).reshape(-1, 3, 3)
        self.fi = R[:, 0].astype(int); self.tid = R[:, 1].astype(int)
        self.row = {(int(f), int(t)): i for i, (f, t) in enumerate(zip(self.fi, self.tid))}
        z = np.load(r/'_pipeline/pitch_H.npz')
        self.H, self.valid, self.fps = z['H_img_to_pitch_yd'], z['valid_mask'], float(z['fps'])
        self.profiles = json.load(open(r/'_pipeline/player_profiles.json'))['tracks']
        roster = json.load(open(r/roster_path))
        self.gk_names = {(p.get('first_name','' )+' '+p.get('last_name','')).strip() for p in roster.get('goalkeepers', []) if isinstance(p, dict)}
        self.raw = json.load(open(r/'_pipeline/tracks_pitch_filtered.json'))
        self.raw_teams = json.load(open(r/'_pipeline/teams_raw_v2.json'))
        self.adaptive = {}
        for i, f in enumerate(self.raw['frames']):
            fi = f.get('win_frame', i)
            for j, t in enumerate(f['tracks']):
                self.adaptive[fi, bbox_key(t['bbox'])] = self.raw_teams['teams'][i][j]

    def set_model(self, windows):
        self.kits = Kits(as_float(windows), tm.learned_scale(self.X), self.fps)

def as_float(x):
    if isinstance(x, list):
        return [as_float(v) for v in x]
    if isinstance(x, np.ndarray):
        return x
    return np.nan if x is None else x

def clear_name(t):
    t['roster_confirmed'] = False
    t.pop('confirmed_jersey', None)
    t.pop('roster_profile', None)

def assign(data, T):
    groups = defaultdict(list)
    for f in T['frames']:
        for t in f['tracks']:
            groups[t['track_id']].append((f['win_frame'], t))
    stats = {}
    for tid, boxes in groups.items():
        boxes.sort(key=lambda x: x[0])
        players = [(f,t) for f,t in boxes if t.get('team') in ('A','B') and not t.get('staff')]
        if not players:
            continue
        ix = [data.row[f,tid] for f,t in players if (f,tid) in data.row][::5]
        frames = data.fi[ix]
        X = data.X[ix]
        stats[tid] = dict(frames=frames, S=data.kits.scores(X,frames), res=data.kits.residuals(X,frames), X=X)
    threshold = residual_threshold([float(np.nanmedian(s['res'])) if np.isfinite(s['res']).any() else np.nan for s in stats.values()])
    changes = []
    details = []
    protected = Counter()
    counts = Counter(); track_counts = defaultdict(set)
    mapped = total_boxes = 0
    for tid, s in stats.items():
        boxes = groups[tid]
        players = [(f,t) for f,t in boxes if t.get('team') in ('A','B') and not t.get('staff')]
        oldc = Counter(t['team'] for f,t in players)
        old = oldc.most_common(1)[0][0]
        votes = Counter()
        for f,t in players:
            total_boxes += 1
            lab = data.adaptive.get((f,bbox_key(t['bbox'])))
            if lab is not None:
                mapped += 1
                votes[lab] += 1
        roles = {t.get('team') for f,t in boxes}
        profile_gk = False
        roster_gk = False
        for f,t in players:
            p = data.profiles.get(str(t.get('profile_track_id')), {})
            if p.get('team') == 'gk':
                profile_gk = True
            rp = t.get('roster_profile') or {}
            if rp.get('player_name') in data.gk_names:
                roster_gk = True
        outlier = is_official(s['res'], threshold)
        reason = None
        if outlier:
            if 'gk' in roles or (votes and votes.most_common(1)[0][0] == 'gk'):
                reason = 'existing or adaptive goalkeeper'
            elif profile_gk or roster_gk:
                reason = 'profile or roster goalkeeper'
            elif roles - {'A','B'}:
                reason = 'track contains a non-player role'
            else:
                sampled = players[::5]
                pts = [pitch(data.H,data.valid,f,t['bbox']) for f,t in sampled]
                if near_goal([p for p in pts if p is not None]):
                    reason = 'near goal, possible goalkeeper'
        if reason:
            protected[reason] += 1
        new = 'umpire' if outlier and reason is None else decide(old,s['S'],s['frames'],votes)
        # Preserve a displayed track that already contains a goalkeeper.
        if 'gk' in roles:
            new = old
        n = 0
        for f,t in players:
            prev = t['team']
            if new != prev:
                k = prev+'>'+new
                counts[k] += 1; track_counts[k].add(tid)
                changes.append((f,tid))
                t['team'] = new
                clear_name(t)
                if new == 'umpire':
                    t['kit_confirmed_umpire'] = True
                n += 1
        if n:
            representative = players[len(players)//2][0]
            details.append(dict(tid=tid, old=old, new=new, boxes=n, start=players[0][0], end=players[-1][0],
                frame=representative, scores=tm.clean_json(fast_median(s['S'])) if len(s['S']) else [],
                residual=tm.clean_json(float(np.nanmedian(s['res']))) if np.isfinite(s['res']).any() else None,
                adaptive=dict(votes)))
    report = dict(
        counts={k:dict(boxes=counts[k],tracks=len(track_counts[k])) for k in ('A>B','B>A','A>umpire','B>umpire')},
        official_threshold=threshold, protected_official_candidates=dict(protected),
        adaptive_mapped_boxes=mapped, player_boxes=total_boxes, changes=details)
    return report, changes

def split_point(S, observation_indices, nobs, min_seg=15):
    """Find the cleanest single switch between the two learned kits."""
    best = None
    for k in range(2,len(S)-2):
        cut = observation_indices[k]
        if cut < min_seg or nobs-cut < min_seg:
            continue
        l, r = S[:k], S[k:]
        l = l[np.isfinite(l)]; r = r[np.isfinite(r)]
        if not len(l) or not len(r):
            continue
        ml, mr = float(np.median(l)), float(np.median(r))
        if (ml > 0) == (mr > 0):
            continue
        diff = abs(ml-mr)
        pl = float(np.mean((l > 0) == (ml > 0)))
        pr = float(np.mean((r > 0) == (mr > 0)))
        if diff >= .50 and pl >= .75 and pr >= .75:
            score = diff*min(pl,pr)
            if best is None or score > best[0]:
                best = (score,k)
    return None if best is None else best[1]

def build_upstream_colour(data, displayed):
    """Map cached displayed-track colours back to the upstream boxes."""
    colour = {}
    for f in displayed['frames']:
        fi=f['win_frame']
        for t in f['tracks']:
            i=data.row.get((fi,t['track_id']))
            if i is not None:
                colour[fi,bbox_key(t['bbox'])]=i
    return colour

def run_splitter(data, displayed):
    """Replacement torso splitter on the adaptive stage output; writes no files."""
    colour=build_upstream_colour(data,displayed)
    T=data.raw
    rows=[list(x) for x in data.raw_teams['teams']]
    obs=defaultdict(list)
    used=set()
    for i,f in enumerate(T['frames']):
        fi=f.get('win_frame',i)
        for j,t in enumerate(f['tracks']):
            used.add(t['track_id'])
            if rows[i][j] in ('A','B'):
                obs[t['track_id']].append((i,j,fi,t))
    sampled={}
    for tid,L in obs.items():
        vals=[]
        for k,(i,j,fi,t) in enumerate(L):
            if k%5==0:
                ix=colour.get((fi,bbox_key(t['bbox'])))
                if ix is not None:
                    vals.append((k,fi,ix))
        sampled[tid]=np.asarray(vals,int).reshape(-1,3)
    # Compute all sampled scores in one vectorised operation.
    nonempty=[(tid,a) for tid,a in sampled.items() if len(a)]
    features={}
    if nonempty:
        allix=np.concatenate([a[:,2] for _,a in nonempty])
        allf=data.fi[allix]
        scores=data.kits.scores(data.X[allix],allf)
        residuals=data.kits.residuals(data.X[allix],allf)
        p=0
        for tid,a in nonempty:
            features[tid]=(a[:,0],a[:,1],scores[p:p+len(a)],residuals[p:p+len(a)])
            p+=len(a)
    threshold=residual_threshold([float(np.median(v[3][np.isfinite(v[3])])) if np.isfinite(v[3]).any() else np.nan for v in features.values()])
    next_id=max(used,default=0)+1
    splits=[]
    changed=Counter()
    right_parts={}
    for tid,L in obs.items():
        if tid not in features:
            continue
        ks,frames,S,res=features[tid]
        cut=None
        if len(L)>=30 and len(S)>=6:
            cut=split_point(combined(S),ks,len(L))
        sides=[(0,len(L),0,len(S))]
        if cut is not None:
            c=int(ks[cut])
            sides=[(0,c,0,cut),(c,len(L),cut,len(S))]
            new_tid=next_id;next_id+=1
            for i,j,fi,t in L[c:]:
                t['track_id']=new_tid
            splits.append(dict(tid=int(tid),new_tid=int(new_tid),cut_frame=int(L[c][2])))
        for side,(lo,hi,sl,sh) in enumerate(sides):
            ss=S[sl:sh];ff=frames[sl:sh]
            official=False
            if is_official(res[sl:sh],threshold):
                pts=[pitch(data.H,data.valid,fi,t['bbox']) for _,_,fi,t in L[lo:hi:5]]
                official=not near_goal([p for p in pts if p is not None])
            labels=Counter(rows[i][j] for i,j,_,_ in L[lo:hi])
            decisions={}
            for old in labels:
                decisions[old]='umpire' if official else decide(old,ss,ff,labels)
            for i,j,fi,t in L[lo:hi]:
                old=rows[i][j];new=decisions[old]
                if old!=new:
                    rows[i][j]=new;changed[old+'>'+new]+=1
    teams=dict(data.raw_teams);teams['teams']=rows
    return T,teams,dict(splits=len(splits),split_details=splits,changed_boxes=dict(changed),official_threshold=threshold)
