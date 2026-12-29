"""Restore names dropped by the combined-sock gate when separate leg evidence supports them."""
from collections import defaultdict, Counter
import numpy as np
from asymmetric_kit_assignment import fast_median

def restore(data,pre,D,T):
    before=pre['drawn'];drawn=dict(D['drawn'])
    candidates=defaultdict(list)
    for k,v in before.items():
        if v is not None and D['drawn'].get(k) is None:
            f,tid=k
            p=D['piece_of'].get((tid,f),pre['piece_of'].get((tid,f)))
            if p is not None:
                candidates[p].append(k)
    boxes={(f['win_frame'],t['track_id']):t for f in T['frames'] for t in f['tracks']}
    names={}
    roster_names={}
    for t in boxes.values():
        rp=t.get('roster_profile') or {}
        if rp.get('jersey_number') is not None and rp.get('player_name'):
            roster_names[str(rp['jersey_number'])]=rp['player_name']
    for rp in data.profiles.values():
        if rp.get('jersey_number') is not None and rp.get('player_name'):
            roster_names.setdefault(str(rp['jersey_number']),rp['player_name'])
    import json
    roster=json.load(open(data.root/'_pipeline/varsity_home_roster.json'))
    for num,v in roster['players'].items():
        if v.get('first_name'):
            roster_names.setdefault(str(num),(v['first_name']+' '+(v.get('last_name') or '')).strip())
    occupied=defaultdict(set)
    for (f,tid),v in drawn.items():
        if v is not None:occupied[f].add(str(v[0]))
    for (f,tid),t in boxes.items():
        if t.get('roster_confirmed'):
            occupied[f].add(str(t.get('confirmed_jersey')))

    restored={};details=[];clashes=0
    for p,keys in candidates.items():
        tid=D['pieces'][p]['tid']
        frames=D['pieces'][p]['frames']
        ix=[data.row[f,tid] for f in frames if (f,tid) in data.row]
        if not ix:continue
        sampled=[i for i in ix if data.fi[i]%5==0]
        if sampled:ix=sampled
        center=int(np.median(frames))
        shirt=fast_median(data.X[ix])
        region_scores=[]
        leg_scores=[]
        L=data.legs[ix]
        regions=[L[:,j] for j in range(4)]
        regions += [L[:,:2].reshape(-1,3),L[:,2:].reshape(-1,3)]
        for j,reg in enumerate(regions):
            x=np.full((1,3,3),np.nan)
            x[0,0]=shirt[0]
            x[0,2]=fast_median(reg)
            score=data.kits.scores(x,np.array([center]))[0]
            sh=score[0];so=score[1]
            if j<4:
                if np.isfinite(so):region_scores.append(float(so))
            else:
                leg_scores.append(float(so) if np.isfinite(so) else None)
        if not len(ix):continue
        shirt_score=float(data.kits.scores(shirt[None,:,:],np.array([center]))[0,0])
        n_a=sum(s>0 for s in region_scores)
        ok=np.isfinite(shirt_score) and shirt_score>0 and len(region_scores)>=2 and n_a*2>=len(region_scores)
        n=0
        if ok:
            for f,t in sorted(keys):
                box=boxes.get((f,t))
                if box is None or box.get('team')!='A' or box.get('staff'):continue
                v=before[f,t];label=str(v[0])
                if label in occupied[f]:
                    clashes+=1;continue
                drawn[f,t]=v;restored[f,t]=v;occupied[f].add(label);n+=1
                box['roster_confirmed']=True
                box['confirmed_jersey']=label
                box['roster_profile']=dict(jersey_number=label,player_name=roster_names.get(label),team='A')
        details.append(dict(piece=int(p),tid=int(tid),candidate_boxes=len(keys),restored_boxes=n,
                            shirt=shirt_score if np.isfinite(shirt_score) else None,
                            regions=region_scores,legs=leg_scores))
    out=dict(D);out['drawn']=drawn
    return out,dict(candidate_boxes=sum(len(v) for v in candidates.values()),restored_boxes=len(restored),
                    restored_tracks=len({t for f,t in restored}),duplicate_conflicts_skipped=clashes,pieces=details)
