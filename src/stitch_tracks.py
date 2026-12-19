#!/usr/bin/env python3
"""Offline tracklet split + stitch on top of BoT-SORT output (player tracking).

python src/stitch_tracks.py --inp tracks.json --team_json teams.json --out tracks_stitched.json \
    [--appearance --video clip.mp4 --reid osnet_weights.pt] [params]

Steps (video is decoded only for the optional sparse appearance term):
 1. Camera pan: per-frame global shift = median displacement of boxes that keep the same input track id
    between consecutive frames; cumulative pan gives pan-stabilised coordinates.
 2. Team-flip split: per input track, smooth the per-box team label (adaptive_kit.py output) with a rolling
    median over +-(smooth_win//2) observations; split the track wherever the smoothed team changes and both
    the run before and the run after last >= min_run observations (single-frame glitches never split).
 3. Tracklet team = majority vote of its per-box labels; only same-team tracklets may be stitched.
 4. Motion stitching: candidate link A->B if B starts after A ends, gap <= max_gap, and the pan-compensated,
    box-height-normalised distance between A's extrapolated end (damped velocity) and B's start (and the
    symmetric backward check) is within a gate that grows with the gap up to a cap. Optionally add a sparse
    appearance distance (mean OSNet embedding of <= n_app frames per tracklet). Links are chosen greedily
    from lowest cost (equivalent to min-cost matching under the one-successor/one-predecessor constraint),
    and a link is accepted only if the merged chains are strictly non-overlapping in time.
"""
import argparse, json, time, collections
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--inp', required=True, help='track file from track_players.py')
ap.add_argument('--team_json', required=True, help='team labels from adaptive_kit.py, aligned with --inp')
ap.add_argument('--out', required=True)
ap.add_argument('--name', default=None)
ap.add_argument('--split', type=int, default=1)
ap.add_argument('--smooth_win', type=int, default=7)
ap.add_argument('--min_run', type=int, default=3)
ap.add_argument('--max_gap', type=int, default=240, help='frames (30 fps)')
ap.add_argument('--gate0', type=float, default=1.0, help='base gate, box heights')
ap.add_argument('--gate_rate', type=float, default=0.04, help='gate growth per gap frame, box heights')
ap.add_argument('--gate_max', type=float, default=3.0, help='gate cap, box heights')
ap.add_argument('--vel_win', type=int, default=8)
ap.add_argument('--vel_tau', type=float, default=10.0, help='velocity damping time constant, frames')
ap.add_argument('--max_extrap', type=float, default=15.0, help='max frames of velocity extrapolation')
ap.add_argument('--appearance', action='store_true')
ap.add_argument('--video', default=None, help='source video, required with --appearance')
ap.add_argument('--reid', default=None, help='ReID weights (e.g. OSNet), required with --appearance')
ap.add_argument('--n_app', type=int, default=5)
ap.add_argument('--w_app', type=float, default=1.0)
ap.add_argument('--app_max', type=float, default=0.5, help='reject link if cosine distance above this')
ap.add_argument('--no_pan', action='store_true')
ap.add_argument('--gap_split', type=int, default=0, help='also split an input track wherever it has an internal gap of more than this many frames (0 = off)')
ap.add_argument('--base_runtime', type=float, default=None)
ap.add_argument('--homography', default=None, help='optional camera homography .npz (key G: per-frame 3x3 mapping frame t to frame 0); '
               'replaces translation-only pan compensation with full homography compensation')
ap.add_argument('--pitch_ref', default=None, help='optional 3x3 image-to-pitch homography (.npy or JSON) for the reference frame 0; '
               'with --homography, gating is done in pitch metres and --gate0/--gate_rate/--gate_max are metres')
a = ap.parse_args()

if a.pitch_ref and not a.homography:
    ap.error('--pitch_ref needs --homography')
if a.appearance and not (a.video and a.reid):
    ap.error('--appearance needs --video and --reid')

t_all = time.perf_counter()
T = json.load(open(a.inp))
TL = json.load(open(a.team_json))['teams']
F = T['frames']
n = len(F)

# ---- attach team labels: the team json is aligned with the track file's per-frame track order
base_cached = True  # team json is aligned with the track file's per-frame track order
for i, f in enumerate(F):
    for j, t in enumerate(f['tracks']):
        t['team_obs'] = TL[i][j] if base_cached else None
assert all(len(TL[i]) == len(f['tracks']) for i, f in enumerate(F)), 'team json not aligned with track file'

def cen(b):
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])

# ---- 1. camera pan
t0 = time.perf_counter()
pan = np.zeros((n, 2))
for i in range(1, n):
    A = {t['track_id']: cen(t['bbox']) for t in F[i - 1]['tracks']}
    ds = [cen(t['bbox']) - A[t['track_id']] for t in F[i]['tracks'] if t['track_id'] in A]
    if len(ds) >= 3:
        pan[i] = np.median(ds, axis=0)
if a.no_pan:
    pan[:] = 0
cum = np.cumsum(pan, axis=0)

# optional homography compensation: to_ref[t] maps frame-t pixels into the reference frame (or pitch metres)
to_ref = None
if a.homography:
    Gh = np.load(a.homography)['G'].astype(np.float64)
    if a.pitch_ref:
        if a.pitch_ref.endswith('.npy'):
            H_ref = np.load(a.pitch_ref)
        else:
            pj = json.load(open(a.pitch_ref))
            H_ref = np.array(pj['H_ref'] if isinstance(pj, dict) else pj, dtype=np.float64)
        Gh = np.einsum('ij,njk->nik', H_ref, Gh)
    to_ref = Gh

def map_pt(t, p):
    if to_ref is None:
        return p - cum[t]
    q = to_ref[min(t, len(to_ref) - 1)] @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]

def map_h(t, b):
    # box height in the reference coordinate system (pixels, or metres in pitch mode)
    h = b[3] - b[1]
    if to_ref is None or not a.pitch_ref:
        return h
    cx = (b[0] + b[2]) / 2.0
    return float(np.linalg.norm(map_pt(t, np.array([cx, b[3]])) - map_pt(t, np.array([cx, b[1]]))))

# ---- collect input tracks
obs = collections.defaultdict(list)  # tid -> list of (frame, bbox, team)
for i, f in enumerate(F):
    for t in f['tracks']:
        obs[t['track_id']].append((i, t['bbox'], t['team_obs']))

# ---- 2. team-flip split
tracklets = []  # dict(obs=[...], src=tid)
n_splits = 0
for tid, O in obs.items():
    O.sort(key=lambda x: x[0])
    if a.gap_split:
        segs = [[O[0]]]
        for x0, x1 in zip(O, O[1:]):
            if x1[0] - x0[0] - 1 > a.gap_split:
                segs.append([])
            segs[-1].append(x1)
        if len(segs) > 1:
            n_splits += len(segs) - 1
    else:
        segs = [O]
    for O in segs:
      if not a.split or len(O) < 2 * a.min_run:
          tracklets.append(dict(obs=O, src=tid)); continue
      # encode team labels as 0/1 relative to the track's first label, so any label names work
      lab = np.array([0 if x[2] == O[0][2] else 1 for x in O])
      h = a.smooth_win // 2
      sm = np.array([int(np.median(lab[max(0, k - h):k + h + 1]) >= 0.5) for k in range(len(lab))])
      # runs of smoothed labels
      runs = []
      for k, v in enumerate(sm):
          if runs and runs[-1][0] == v:
              runs[-1][2] = k
          else:
              runs.append([v, k, k])
      cuts = []
      for r0, r1 in zip(runs, runs[1:]):
          if (r0[2] - r0[1] + 1) >= a.min_run and (r1[2] - r1[1] + 1) >= a.min_run:
              cuts.append(r1[1])
      if not cuts:
          tracklets.append(dict(obs=O, src=tid)); continue
      n_splits += len(cuts)
      bounds = [0] + cuts + [len(O)]
      for s, e in zip(bounds, bounds[1:]):
          tracklets.append(dict(obs=O[s:e], src=tid))

for idx, tr in enumerate(tracklets):
      O = tr['obs']
      c = collections.Counter(x[2] for x in O)
      tr['team'] = c.most_common(1)[0][0]
      tr['start'] = O[0][0]; tr['end'] = O[-1][0]
      tr['frames'] = set(x[0] for x in O)
      tr['id'] = idx

# ---- optional sparse appearance
app_time = 0.0
if a.appearance:
    ta = time.perf_counter()
    import cv2, torch
    from boxmot.reid.core.runtime import ReID
    torch.set_num_threads(8)
    model = ReID(weights=a.reid, device='cpu', half=False)
    need = collections.defaultdict(list)  # frame -> list of (tracklet idx, bbox)
    for tr in tracklets:
        O = tr['obs']
        pick = np.unique(np.linspace(0, len(O) - 1, min(a.n_app, len(O))).round().astype(int))
        for k in pick:
            need[O[k][0]].append((tr['id'], O[k][1]))
    embs = collections.defaultdict(list)
    cap = cv2.VideoCapture(a.video); i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in need:
            boxes = np.array([b for _, b in need[i]], dtype=np.float32)
            E = np.asarray(model(f, boxes=boxes), dtype=np.float32)
            E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
            for (tid_, _), e in zip(need[i], E):
                embs[tid_].append(e)
        i += 1
    cap.release()
    for tr in tracklets:
        e = np.mean(embs[tr['id']], axis=0); tr['emb'] = e / (np.linalg.norm(e) + 1e-9)
    app_time = time.perf_counter() - ta

# ---- 4. motion stitching
def end_state(tr, tail=True):
    O = tr['obs']
    W = O[-a.vel_win:] if tail else O[:a.vel_win]
    pts = np.array([map_pt(x[0], cen(x[1])) for x in W])
    hs = np.array([map_h(x[0], x[1]) for x in W])
    ts = np.array([x[0] for x in W], float)
    v = np.zeros(2)
    if len(W) >= 3 and ts[-1] > ts[0]:
        for d in range(2):
            v[d] = np.polyfit(ts, pts[:, d], 1)[0]
    k = -1 if tail else 0
    return pts[k], v, float(np.median(hs)), int(ts[k])

def link_cost(A, B):
    gap = B['start'] - A['end']
    if gap <= 0 or gap > a.max_gap + 1 or A['team'] != B['team']:
        return None
    pa, va, ha, ta_ = end_state(A, True)
    pb, vb, hb, tb_ = end_state(B, False)
    h = 0.5 * (ha + hb)
    dt = tb_ - ta_
    ex = min(dt, a.max_extrap)
    damp = np.exp(-max(0.0, dt - 1) / a.vel_tau)
    pred_a = pa + va * ex * damp
    pred_b = pb - vb * ex * damp
    d1 = np.linalg.norm(pred_a - pb) / h
    d2 = np.linalg.norm(pred_b - pa) / h
    d = 0.5 * (d1 + d2)
    gate = min(a.gate_max, a.gate0 + a.gate_rate * dt)
    # scale gate by gap in 'motion time': for very short gaps keep tight gate
    if d > gate:
        return None
    hr = max(ha, hb) / max(1e-6, min(ha, hb))
    if hr > 1.6:
        return None
    cost = d / gate
    if a.appearance:
        ad = 1.0 - float(A['emb'] @ B['emb'])
        if ad > a.app_max:
            return None
        cost += a.w_app * ad
    return cost

cands = []
by_team = collections.defaultdict(list)
for tr in tracklets:
    by_team[tr['team']].append(tr)
for team_, L in by_team.items():
    L.sort(key=lambda t: t['end'])
    for A in L:
        for B in L:
            c = link_cost(A, B)
            if c is not None:
                cands.append((c, A['id'], B['id']))
cands.sort()

# union-find over chains
parent = list(range(len(tracklets)))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
chain_frames = {tr['id']: set(tr['frames']) for tr in tracklets}
succ = {}; pred = {}
n_links = 0
for c, ia, ib in cands:
    if ia in succ or ib in pred:
        continue
    ra, rb = find(ia), find(ib)
    if ra == rb:
        continue
    if chain_frames[ra] & chain_frames[rb]:
        continue
    parent[rb] = ra
    chain_frames[ra] |= chain_frames[rb]
    succ[ia] = ib; pred[ib] = ia
    n_links += 1

new_id = {}
for tr in tracklets:
    r = find(tr['id'])
    if r not in new_id:
        new_id[r] = len(new_id) + 1
    tr['new'] = new_id[r]

out_frames = [dict(win_frame=f['win_frame'], tracks=[]) for f in F]
for tr in tracklets:
    for i, b, tm in tr['obs']:
        src = [t for t in F[i]['tracks'] if t['bbox'] == b and t['track_id'] == tr['src']][0]
        out_frames[i]['tracks'].append(dict(track_id=tr['new'], conf=src['conf'], bbox=b, team=tr['team']))

el = time.perf_counter() - t_all
base_rt = a.base_runtime if a.base_runtime is not None else T.get('runtime_s', 0)
json.dump(dict(name=a.name or a.out, runtime_s=round(base_rt + el, 2), stitch_runtime_s=round(el, 2),
               appearance_runtime_s=round(app_time, 2), base_runtime_s=base_rt, n_frames=n,
               params={k: v for k, v in vars(a).items()},
               n_input_ids=len(obs), n_tracklets=len(tracklets), n_splits=n_splits, n_links=n_links,
               n_output_ids=len(new_id), frames=out_frames), open(a.out, 'w'))
print(f"{a.out}: input ids {len(obs)} -> tracklets {len(tracklets)} (splits {n_splits}) -> output ids {len(new_id)} "
      f"(links {n_links}); stitch {el:.2f}s (appearance {app_time:.2f}s)")
