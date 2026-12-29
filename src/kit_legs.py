"""Sample the two legs separately. No track, frame or opponent-specific rules."""
import os,sys,json,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2

def region(lab,ok,ya,yb,xa,xb):
    h,w=ok.shape
    y0=int(ya*h);y1=max(y0+1,int(yb*h))
    x0=int(xa*w);x1=max(x0+1,int(xb*w))
    m=ok[y0:y1,x0:x1]
    if m.size==0 or m.sum()<max(4,.10*m.size):
        return [np.nan]*3
    px=lab[y0:y1,x0:x1][m]
    v=np.median(px,axis=0).astype(float)
    return [float(v[0]),float(v[1]-128),float(v[2]-128)]

def extract_legs(frame,bbox):
    """Four regions: left upper, left lower, right upper, right lower sock."""
    x1,y1,x2,y2=[int(round(z)) for z in bbox]
    x1=max(0,x1);y1=max(0,y1);x2=min(frame.shape[1],x2);y2=min(frame.shape[0],y2)
    h=y2-y1;w=x2-x1
    if h<6 or w<4:
        return [[np.nan]*3 for _ in range(4)]
    c=frame[y1:y2,x1:x2]
    # Convert only the lower part, keeping coordinates relative to the full box.
    start=int(.66*h)
    lower=c[start:max(start+1,int(.90*h))]
    if lower.size==0:
        return [[np.nan]*3 for _ in range(4)]
    hsv=cv2.cvtColor(lower,cv2.COLOR_BGR2HSV)
    ok=cv2.dilate(cv2.inRange(hsv,(30,40,30),(95,255,255)),np.ones((3,3),np.uint8))==0
    lab=cv2.cvtColor(lower,cv2.COLOR_BGR2Lab)
    return [
        region(lab,ok,0,.5,.15,.50),
        region(lab,ok,.5,1,.15,.50),
        region(lab,ok,0,.5,.50,.85),
        region(lab,ok,.5,1,.50,.85)]

def robust_socks(L,scale):
    """Choose, per frame, the leg-region colour most consistent with the other regions."""
    L=np.asarray(L,float)
    out=np.full((len(L),3),np.nan)
    for s in range(0,len(L),20000):
        x=L[s:s+20000]
        valid=np.isfinite(x).all(axis=2)
        diff=(x[:,:,None,:]-x[:,None,:,:])/scale
        d=np.sqrt(np.sum(diff*diff,axis=3))
        pair=valid[:,:,None]&valid[:,None,:]
        cost=np.where(pair,d,0).sum(axis=2)
        cost=np.where(valid,cost,np.inf)
        k=cost.argmin(axis=1)
        ok=valid.any(axis=1)
        rows=np.flatnonzero(ok)
        out[s+rows]=x[rows,k[rows]]
    return out

def main(argv=None):
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root')
    ap.add_argument('video')
    ap.add_argument('bands')
    a=ap.parse_args(argv)
    root=Path(a.root).resolve()
    os.chdir(root);sys.path[:0]=[str(Path(__file__).resolve().parent),str(root)]
    import safe_output as wg
    R=np.load(a.bands)['rows']
    T=json.load(open(root/'v5/tracks_cleaned_v5.json'))['frames']
    need=defaultdict(list)
    for i,(f,t) in enumerate(R[:,:2].astype(int)):
        if f%5==0:need[int(f)].append((i,int(t)))
    L=np.full((len(R),4,3),np.nan,dtype=np.float32)
    d=wg.new_run_dir(str(root),'kit_legs');wg.set_run_dir(d)
    t0=time.perf_counter()
    cap=cv2.VideoCapture(a.video)
    last=max(need,default=-1)
    for f in range(last+1):
        if f not in need:
            if not cap.grab():raise RuntimeError(f'video ended at frame {f}')
            continue
        ok,img=cap.read()
        if not ok:raise RuntimeError(f'video ended at frame {f}')
        boxes={int(t['track_id']):t['bbox'] for t in T[f]['tracks']}
        for i,t in need[f]:
            if t in boxes:L[i]=extract_legs(img,boxes[t])
    cap.release()
    elapsed=time.perf_counter()-t0
    wg.save_npz(os.path.join(d,'legs.npz'),rows=R[:,:2],legs=L,compressed=True)
    wg.dump_json(dict(seconds=elapsed,sampled_every_frames=5),os.path.join(d,'extraction.json'),indent=1)
    print(d)

def apply_leg_cache(R,path):
    """Replace sock colours with robust two-leg colours, filling gaps of at most five frames."""
    z=np.load(path)
    if not np.array_equal(z['rows'],R[:,:2]):
        raise ValueError('leg cache does not match colour rows')
    L=z['legs'].astype(float)
    fi=R[:,0].astype(int);tid=R[:,1].astype(int)
    old=R[:,10:13].astype(float)
    finite=old[np.isfinite(old).all(axis=1)]
    scale=finite[::5].std(axis=0)
    scale=np.where(scale>1e-6,scale,1.)
    robust=robust_socks(L,scale)
    sampled=fi%5==0
    filled=old.copy()
    filled[sampled]=np.where(np.isfinite(robust[sampled]),robust[sampled],old[sampled])
    order=np.lexsort((fi,tid))
    # Build boundaries on sorted track IDs.
    sorted_t=tid[order]
    bounds=np.r_[0,np.flatnonzero(np.diff(sorted_t))+1,len(order)]
    for a,b in zip(bounds[:-1],bounds[1:]):
        ix=order[a:b]
        src=ix[np.isfinite(robust[ix]).all(axis=1)]
        if not len(src):continue
        sf=fi[src];ff=fi[ix]
        pos=np.searchsorted(sf,ff)
        left=src[np.clip(pos-1,0,len(src)-1)]
        right=src[np.clip(pos,0,len(src)-1)]
        dl=np.abs(fi[left]-ff);dr=np.abs(fi[right]-ff)
        nearest=np.where(dl<=dr,left,right)
        ok=np.minimum(dl,dr)<=5
        dest=ix[ok]
        filled[dest]=robust[nearest[ok]]
    out=R.copy()
    out[:,10:13]=filled
    return out,L

if __name__=='__main__':
    main()
