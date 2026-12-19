#!/usr/bin/env python3
"""Adaptive per-game kit classifier v3: v1 team clustering + REF/GK bucket from distance to both team centroids,
goalkeeper colour rule, and splitting of tracks that switch between REF/GK and a team.

Input should be the on-field tracks from pitch_mask.py, so off-field objects do not take part in the clustering.

python adaptive_kit_v3.py --tracks tracks_onfield.json --video clip.mp4 --out teams_v3.json \
    --out_tracks tracks_v3split.json --out_teams_split teams_v3split.json

Steps 1-3 are identical to frozen adaptive_kit.py (v1): turf-masked shirt Lab per box, per-track median, k-means k=2
(20 restarts, seed 0) on standard-scaled shirt Lab of fit tracks (length >= min_len, median height 0.6-1.6x median).
A = darker cluster, B = lighter cluster.

4. REF/GK bucket 'other'. Team centroids are the length-weighted mean shirt Lab of each cluster's fit tracks after
   dropping extreme members (distance to own centre > median + 3 MAD). Distances use the v1 standard-scaled Lab space.
   A track is 'other' if it is far from BOTH centroids (min distance > OTHER_D x centroid separation) AND its shirt is
   yellow-type (b > max team b + YELLOW_DB, bright yellow umpire shirts).
   A track is also 'other' (goalkeeper) if its median shirt saturation >= GK_S, the median hue of its saturated shirt
   pixels is within [GK_HUE_LO, GK_HUE_HI] (teal / cyan), its Lab a <= GK_A, and it has at least GK_MIN_LEN boxes.
   Goalkeepers must wear a colour different from all outfield players; blue outfield shirts have hue >= 107 and a
   clearly positive a, and white shirts are unsaturated.
5. REF/GK <-> team splitting. Each box is flagged REF/GK if its own shirt colour is yellow-type or goalkeeper-type;
   boxes without a usable shirt colour take the nearest known value. The flags are smoothed by majority over +-3
   observations. A track is split only if it is REF/GK as a whole, is not a goalkeeper, changes between REF/GK and a
   team exactly once, both runs last >= OTHER_SPLIT_RUN observations, and the team-side part is not still far from both
   team centroids. This catches a track that follows an official and then jumps to a player. There is no general
   team A <-> team B flip splitting.
6. Segment label = 'other' if the segment is REF/GK, else the v1 track label for unsplit tracks, else the segment's
   majority nearest-team vote.

Outputs:
  --out            teams aligned with the INPUT track file (per box segment labels), plus diagnostics.
  --out_tracks     split track file (same boxes, ids split at flips) for stitch_tracks.py.
  --out_teams_split teams aligned with --out_tracks, for stitch_tracks.py --team_json (only same-label tracklets stitch,
                   so 'other' never merges into A or B).
"""
import argparse, json, time, collections
import cv2, numpy as np
from sklearn.cluster import KMeans

ap = argparse.ArgumentParser()
ap.add_argument('--tracks', required=True); ap.add_argument('--video', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--out_tracks', default=None); ap.add_argument('--out_teams_split', default=None)
ap.add_argument('--min_len', type=int, default=10)
ap.add_argument('--smooth_win', type=int, default=7)
ap.add_argument('--other_d', type=float, default=0.6)
ap.add_argument('--yellow_db', type=float, default=10.0)
ap.add_argument('--gk_s', type=float, default=60.0)
ap.add_argument('--gk_hue_lo', type=float, default=86.0)
ap.add_argument('--gk_hue_hi', type=float, default=109.0)
ap.add_argument('--gk_a', type=float, default=1.0)
ap.add_argument('--gk_min_len', type=int, default=10)
ap.add_argument('--other_split_run', type=int, default=8, help='split a track where REF/GK and team labels each hold for this many observations')
a = ap.parse_args()

T = json.load(open(a.tracks))
by = {f['win_frame']: f['tracks'] for f in T['frames']}

def region_feat(img, mask_ok, y0, y1, x0, x1):
    c = img[y0:y1, x0:x1]; m = mask_ok[y0:y1, x0:x1]
    if c.size == 0 or m.sum() < 0.2 * m.size:
        return [np.nan, np.nan, np.nan]
    px = c[m].astype(float)
    return [float(np.median(px[:, 0])), float(np.median(px[:, 1])) - 128, float(np.median(px[:, 2])) - 128]

def box_feat(f, b):
    x1, y1, x2, y2 = [int(round(z)) for z in b]
    x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(f.shape[1], x2), min(f.shape[0], y2)
    c = f[y1:y2, x1:x2]
    if c.size == 0 or c.shape[0] < 6 or c.shape[1] < 4:
        return [np.nan] * 8
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 40, 30), (95, 255, 255))
    green = cv2.dilate(green, np.ones((3, 3), np.uint8))
    ok = green == 0
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2Lab)
    h, w = c.shape[:2]
    up = region_feat(lab, ok, int(.15 * h), max(int(.15 * h) + 1, int(.45 * h)), int(.25 * w), max(int(.25 * w) + 1, int(.75 * w)))
    lo = region_feat(lab, ok, int(.50 * h), max(int(.50 * h) + 1, int(.72 * h)), int(.25 * w), max(int(.25 * w) + 1, int(.75 * w)))
    hs = hsv[int(.15 * h):max(int(.15 * h) + 1, int(.45 * h)), int(.25 * w):max(int(.25 * w) + 1, int(.75 * w))]
    hs_ok = ok[int(.15 * h):max(int(.15 * h) + 1, int(.45 * h)), int(.25 * w):max(int(.25 * w) + 1, int(.75 * w))]
    if hs.size == 0 or hs_ok.sum() < 0.2 * hs_ok.size:
        hue_sat = [np.nan, np.nan]
    else:
        px = hs[hs_ok].astype(float)
        chrom = px[px[:, 1] > 40]
        hue_sat = [float(np.median(chrom[:, 0])) if len(chrom) > 5 else np.nan, float(np.median(px[:, 1]))]
    return up + lo + hue_sat

t0 = time.perf_counter()
cap = cv2.VideoCapture(a.video); feats = {}; i = 0
obs = collections.defaultdict(list)  # tid -> list of (frame, j, conf, height)
heights = []
while True:
    ok, f = cap.read()
    if not ok: break
    for j, t in enumerate(by.get(i, [])):
        feats[(i, j)] = box_feat(f, t['bbox'])
        obs[t['track_id']].append((i, j, t.get('conf', 1.0), t['bbox'][3] - t['bbox'][1]))
        heights.append(t['bbox'][3] - t['bbox'][1])
    i += 1
cap.release()

tids = sorted(obs)
X = []; meta = []
for tid in tids:
    o = obs[tid]
    sel = [x for x in o if x[2] >= 0.30] or o
    F = np.array([feats[(x[0], x[1])] for x in sel], float)
    with np.errstate(all='ignore'):
        v = np.nanmedian(F, axis=0)
    X.append(v); meta.append(dict(tid=tid, n=len(o), h=float(np.median([x[3] for x in o]))))
X = np.array(X)
HS = X[:, 6:8].copy()
for c in range(2):
    col = HS[:, c]; med = np.nanmedian(col); col[np.isnan(col)] = med
meta_n = np.array([m['n'] for m in meta])
X = X[:, :6]
for c in range(X.shape[1]):
    col = X[:, c]; med = np.nanmedian(col); col[np.isnan(col)] = med
med_h = float(np.median(heights))
fit = np.array([m['n'] >= a.min_len and 0.6 * med_h <= m['h'] <= 1.6 * med_h for m in meta])
if fit.sum() < 4: fit = np.ones(len(meta), bool)
S = X[:, :3]
mu, sd = S[fit].mean(0), S[fit].std(0); sd = np.where(sd > 1e-6, sd, 1.0)
Z = (S - mu) / sd
km = KMeans(n_clusters=2, n_init=20, random_state=0).fit(Z[fit])
lab = km.predict(Z)
shirtL = [np.median([X[k, 0] for k in range(len(X)) if lab[k] == c]) for c in (0, 1)]
dark = int(np.argmin(shirtL))
team_name = {dark: 'A', 1 - dark: 'B'}
v1_team = {meta[k]['tid']: team_name[lab[k]] for k in range(len(meta))}

# ---- 4. outlier bucket
def wmean(P, w):
    return (P * w[:, None]).sum(0) / max(w.sum(), 1e-9)
W = np.array([m['n'] for m in meta], float)
cent = {}
for c in (0, 1):
    m = (lab == c) & fit
    cc = wmean(S[m], W[m])
    d = np.linalg.norm((S[m] - cc) / sd, axis=1)
    md = np.median(d); mad = np.median(np.abs(d - md)) * 1.4826
    idx = np.where(m)[0][d <= md + 3 * max(mad, 1e-6)]
    cent[c] = wmean(S[idx], W[idx])
Cs = {c: (cent[c] - mu) / sd for c in (0, 1)}
sep = float(np.linalg.norm(Cs[0] - Cs[1]))
d0 = np.linalg.norm(Z - Cs[0], axis=1); d1 = np.linalg.norm(Z - Cs[1], axis=1)
dmin = np.minimum(d0, d1)
a_max = max(cent[0][1], cent[1][1]); b_max = max(cent[0][2], cent[1][2])
yellow = S[:, 2] > b_max + a.yellow_db
far = dmin > a.other_d * sep
is_other = far & yellow   # yellow-type officials; goalkeepers are added below

# v3 goalkeeper rule. By the rules a goalkeeper wears a colour different from every outfield player, and keepers
# also wear a helmet and leg pads. Keepers seen here wear teal / cyan kit (dark or light), whose shirt hue sits in a
# narrow band (about 86 to 104 in OpenCV hue) with clear saturation, while blue outfield shirts have hue >= 107 and
# white shirts are unsaturated. A track is a keeper when its median shirt saturation >= GK_S, its median hue of
# saturated shirt pixels is within [GK_HUE_LO, GK_HUE_HI], and its Lab a is <= GK_A (teal is neutral or greenish in a,
# blue shirts are reddish in a).
gk = (HS[:, 1] >= a.gk_s) & (HS[:, 0] >= a.gk_hue_lo) & (HS[:, 0] <= a.gk_hue_hi) & (S[:, 1] <= a.gk_a) & (meta_n >= a.gk_min_len)
is_other = is_other | gk
other_kind = {meta[k]['tid']: ('goalkeeper' if gk[k] else 'yellow') for k in range(len(meta)) if is_other[k]}

# ---- 5. per-box labels + REF/GK <-> team splitting (v3; no general team-flip splitting)
idx_of = {meta[k]['tid']: k for k in range(len(meta))}
h = a.smooth_win // 2
seg_of_box = {}   # (frame, j) -> segment id
seg_label = {}    # segment id -> label
next_id = max(tids) + 1 if tids else 1
splits = []
A_c, B_c = Cs[dark], Cs[1 - dark]
R = a.other_split_run

def box_other_flags(o):
    """per observation: 2 = yellow-type official, 3 = goalkeeper colour, 0 = neither (raw, unsmoothed)"""
    out = []
    for x in o:
        fv = feats[(x[0], x[1])]
        yel = (not np.isnan(fv[2])) and fv[2] > b_max + a.yellow_db
        hue, sat = fv[6], fv[7]
        gkk = (not np.isnan(hue)) and (not np.isnan(sat)) and sat >= a.gk_s and a.gk_hue_lo <= hue <= a.gk_hue_hi \
            and (not np.isnan(fv[1])) and fv[1] <= a.gk_a
        out.append(2 if yel else (3 if gkk else 0))
    return np.array(out)

for tid in tids:
    o = sorted(obs[tid], key=lambda x: x[0])
    k0 = idx_of[tid]
    raw = box_other_flags(o)
    # boxes without a usable shirt colour are unknown: they take the nearest known value
    valid = np.array([not np.isnan(feats[(x[0], x[1])][2]) for x in o])
    isoth = (raw > 0).astype(int)
    if valid.any() and not valid.all():
        vk = np.where(valid)[0]
        for q in np.where(~valid)[0]:
            isoth[q] = isoth[vk[np.argmin(np.abs(vk - q))]]
    # smooth: majority over +-h observations, yellow/keeper counted together as REF/GK
    sm = np.array([int(np.mean(isoth[max(0, q - h):q + h + 1]) >= 0.5) for q in range(len(o))])
    # confident runs: a box is confident only if it agrees with its smoothed value and ... use runs of smoothed labels
    runs = []
    for q, v in enumerate(sm):
        if runs and runs[-1][0] == v: runs[-1][2] = q
        else: runs.append([int(v), q, q])
    long_runs = [r for r in runs if r[2] - r[1] + 1 >= R]
    cuts = []
    for r0, r1 in zip(long_runs, long_runs[1:]):
        if r0[0] != r1[0]:
            cuts.append(r1[1])
    if gk[k0] or not is_other[k0] or len(cuts) != 1:
        cuts = []  # split only a track that is REF/GK as a whole and changes REF/GK <-> team exactly once
    if not cuts:
        sid = tid
        seg_label[sid] = 'other' if is_other[k0] else v1_team[tid]
        for x in o: seg_of_box[(x[0], x[1])] = sid
        continue
    if cuts:
        c0 = cuts[0]
        for s0, e0 in ((0, c0), (c0, len(o))):
            if int((sm[s0:e0] == 1).sum()) * 2 > (e0 - s0):
                continue
            F = np.array([feats[(x[0], x[1])][:3] for x in o[s0:e0]], float)
            with np.errstate(all='ignore'):
                med = np.nanmedian(F, axis=0)
            if np.isnan(med).any():
                cuts = []; break
            z = (med - mu) / sd
            dm = min(np.linalg.norm(z - Cs[0]), np.linalg.norm(z - Cs[1]))
            if dm > a.other_d * sep:
                cuts = []; break  # the team-side part is still far from both team centroids: no real switch
    bounds = [0] + cuts + [len(o)]
    new_ids = []
    for s_i, (s0, e0) in enumerate(zip(bounds, bounds[1:])):
        sid = tid if s_i == 0 else next_id
        if s_i > 0: next_id += 1; new_ids.append(sid)
        seg_is_other = int((sm[s0:e0] == 1).sum()) * 2 > (e0 - s0)
        if seg_is_other:
            seg_label[sid] = 'other'
        else:
            # team of the segment: majority of confident per-box nearest-team votes, else the v1 track label
            F = np.array([feats[(x[0], x[1])][:3] for x in o[s0:e0]], float)
            votes = []
            for row in F:
                if np.isnan(row).any(): continue
                z = (row - mu) / sd
                votes.append('A' if np.linalg.norm(z - A_c) < np.linalg.norm(z - B_c) else 'B')
            c = collections.Counter(votes)
            if not cuts or not votes or c['A'] == c['B']: seg_label[sid] = v1_team[tid]
            else: seg_label[sid] = c.most_common(1)[0][0]
            if len(votes) == 0: seg_label[sid] = v1_team[tid]
        for x in o[s0:e0]:
            seg_of_box[(x[0], x[1])] = sid
    splits.append(dict(track=tid, cuts_at_frames=[int(o[c][0]) for c in cuts], new_ids=new_ids))

teams_in = [[seg_label[seg_of_box[(n, j)]] for j in range(len(fr['tracks']))] for n, fr in enumerate(T['frames'])]
track_label = {}
for tid in tids:
    o = obs[tid]
    c = collections.Counter(seg_label[seg_of_box[(x[0], x[1])]] for x in o)
    track_label[tid] = c.most_common(1)[0][0]
el = time.perf_counter() - t0
diag = {str(meta[k]['tid']): dict(n=meta[k]['n'], shirt=[round(float(v), 1) for v in S[k]], d_min=round(float(dmin[k]), 2),
        far=bool(far[k]), yellow=bool(yellow[k]), gk=bool(gk[k]), v1=v1_team[meta[k]['tid']], v2=track_label[meta[k]['tid']]) for k in range(len(meta))}
json.dump(dict(teams=teams_in, track_team={str(k): v for k, v in track_label.items()}, track_team_v1={str(k): v for k, v in v1_team.items()},
               other_tracks=sorted(int(meta[k]['tid']) for k in range(len(meta)) if is_other[k]), other_kind={str(k): v for k, v in other_kind.items()},
               splits=splits, centroids_lab={team_name[c]: [round(float(v), 1) for v in cent[c]] for c in (0, 1)}, separation_std=round(sep, 3),
               params=dict(other_d=a.other_d, yellow_db=a.yellow_db, gk_s=a.gk_s, gk_hue=[a.gk_hue_lo, a.gk_hue_hi], gk_a=a.gk_a),
               diag=diag, runtime_s=round(el, 2)), open(a.out, 'w'))
if a.out_tracks:
    T2 = dict(T); T2['name'] = str(T.get('name', '')) + '_v3split'
    T2['frames'] = [dict(f, tracks=[dict(t, track_id=int(seg_of_box[(n, j)])) for j, t in enumerate(f['tracks'])]) for n, f in enumerate(T['frames'])]
    json.dump(T2, open(a.out_tracks, 'w'))
    if a.out_teams_split:
        ts = [[seg_label[t['track_id']] for t in f['tracks']] for f in T2['frames']]
        json.dump(dict(teams=ts), open(a.out_teams_split, 'w'))
cnt = collections.Counter(track_label.values())
print(f"{a.out}: {len(tids)} tracks, labels {dict(cnt)}, other {other_kind}, splits {[(s['track'], s['cuts_at_frames']) for s in splits]}, {el:.2f}s")
