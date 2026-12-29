"""Runtime lookup for precomputed kit decisions. Does not load video, colour data or fit a model."""
import argparse, hashlib, json, os, pickle, sys, time
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def apply_lookup(D, T, L):
    """Apply saved per-box changes and reject inputs that differ from the offline inputs."""
    drawn=dict(D['drawn'])
    missing=object()
    for k,before,after in L['drawn']:
        if drawn.get(k,missing)!=before:
            raise ValueError(f'drawn input differs from offline cache at {k}')
        drawn[k]=after
    changes=L['tracks']
    found=0
    for f in T['frames']:
        fi=f['win_frame']
        boxes=f['tracks']
        for j,t in enumerate(boxes):
            c=changes.get((fi,t['track_id']))
            if c is not None:
                before,after=c
                if t!=before:
                    raise ValueError(f'track input differs from offline cache at {(fi,t["track_id"])}')
                boxes[j]=after.copy()
                found+=1
    if found!=len(changes):
        raise ValueError('some cached track boxes are missing from the input')
    out=dict(D)
    out['drawn']=drawn
    return out,T

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root')
    ap.add_argument('lookup')
    ap.add_argument('drawn_in')
    ap.add_argument('tracks_in')
    ap.add_argument('drawn_out')
    ap.add_argument('--tracks-out')
    ap.add_argument('--run-dir',required=True)
    a=ap.parse_args()
    root=str(Path(a.root).resolve())
    sys.path.insert(0,root)
    import safe_output as wg
    wg.set_run_dir(a.run_dir)
    with open(a.lookup,'rb') as f:L=pickle.load(f)
    with open(a.drawn_in,'rb') as f:D=pickle.load(f)
    if a.tracks_in.endswith('.pkl'):
        with open(a.tracks_in,'rb') as f:T=pickle.load(f)
    else:
        with open(a.tracks_in) as f:T=json.load(f)
    out,T=apply_lookup(D,T,L)
    wg.dump_pickle(out,os.path.join(a.run_dir,os.path.basename(a.drawn_out)))
    if a.tracks_out:
        wg.dump_json(T,os.path.join(a.run_dir,os.path.basename(a.tracks_out)))

if __name__=='__main__':
    main()
