"""v6.18c: restrict names to continuous subpieces supported by the learned kit."""
from collections import defaultdict
import numpy as np
from asymmetric_kit_assignment import combined, clear_name

def subdivide(tid, frames, data):
    frames = sorted(set(int(f) for f in frames))
    cuts = set()
    gaps = kit = 0
    for a,b in zip(frames,frames[1:]):
        if b-a > 4:
            cuts.add(b); gaps += 1
    colour = [(f,data.row[f,tid]) for f in frames if (f,tid) in data.row][::5]
    if len(colour) >= 20:
        cf = np.array([f for f,_ in colour],int)
        ix = [i for _,i in colour]
        c = combined(data.kits.scores(data.X[ix],cf))
        k = 10
        while k+10 <= len(c):
            left=c[k-10:k]; right=c[k:k+10]
            left=left[np.isfinite(left)]; right=right[np.isfinite(right)]
            if len(left) and len(right):
                l=float(np.median(left)); r=float(np.median(right))
                if l*r < 0 and abs(l-r) >= .50:
                    cuts.add(int(cf[k])); kit += 1
                    k += 10
                    continue
            k += 1
    parts=[]
    for f in frames:
        if not parts or f in cuts:
            parts.append([])
        parts[-1].append(f)
    return parts,gaps,kit

def restrict(data,D,T,reads):
    drawn=dict(D['drawn'])
    pieces=D['pieces']; piece_of=D['piece_of']
    named=defaultdict(list)
    for (fi,tid),v in drawn.items():
        if v is not None:
            p=piece_of.get((tid,fi))
            named[tid,p].append(fi)
    removed={}
    stats=defaultdict(int)
    for (tid,p),fs in named.items():
        if p is not None and 0 <= int(p) < len(pieces):
            frames=pieces[int(p)]['frames']
        else:
            stats['pieces_without_mapping'] += 1
            frames=fs
        parts,gaps,kit=subdivide(tid,set(frames)|set(fs),data)
        stats['gap_cuts']+=gaps; stats['kit_cuts']+=kit
        present=set(fs)
        for part in parts:
            active=[f for f in part if f in present]
            if not active:
                continue
            ix=[data.row[f,tid] for f in part[::5] if (f,tid) in data.row]
            if not ix:
                ix=[data.row[f,tid] for f in part if (f,tid) in data.row]
            opponent=False
            if ix:
                c=combined(data.kits.scores(data.X[ix],data.fi[ix]))
                c=c[np.isfinite(c)]
                opponent=bool(len(c) and np.median(c)<0)
            supported=set()
            if any(isinstance(drawn[f,tid],tuple) and drawn[f,tid][1]=='single_digit_clean' for f in active):
                for f in part:
                    entry=reads.get(f'{f}:{tid}') or {}
                    for read in entry.get('reads',[]):
                        supported.add(str(read[0]))
            for f in active:
                v=drawn[f,tid]
                label=str(v[0] if isinstance(v,tuple) else v)
                single=isinstance(v,tuple) and v[1]=='single_digit_clean'
                reason='opponent kit' if opponent else ('single digit without a read in subpiece' if single and label not in supported else None)
                if reason:
                    removed[f,tid]=dict(label=label,source=v[1] if isinstance(v,tuple) else None,reason=reason)
                    stats[reason]+=1
                    drawn[f,tid]=None
    for f in T['frames']:
        fi=f['win_frame']
        for t in f['tracks']:
            if (fi,t['track_id']) in removed:
                clear_name(t)
    out=dict(D);out['drawn']=drawn
    return out,dict(stats),removed
