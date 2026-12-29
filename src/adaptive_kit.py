#!/usr/bin/env python3
"""Adaptive per-game kit classifier, zero ground truth.

python adaptive_kit.py --tracks tracks.json --video clip.mp4 --out teams.json [--min_len 10]

1. Per tracked box: crop the box; mask green turf pixels (HSV H 30-95, S >= 40, V >= 30) and dilate the mask by 1 px
   so grass edges don't bleed into kit colour. Upper torso (shirt) = rows 15-45% of box height, cols 25-75% of width;
   lower torso (shorts/skirt, stored for inspection, not used for clustering) = rows 50-72%, cols 25-75%. Features = median Lab (L, a, b) of unmasked pixels in each region
   (region ignored if fewer than 20% of its pixels survive the mask).
2. Aggregate per track id: median of each feature over the track's confident frames (conf >= 0.30; all frames if none).
3. Cluster tracklets into 2 teams with k-means (k=2, 20 restarts, seed 0) on robust-standardised tracklet features.
   Tracklets used for fitting: length >= min_len frames and median height between 0.6x and 1.6x the median height of all
   boxes (drops tiny distant figures, very short fragments). Other tracklets get the nearest cluster centre.
4. Output {"teams": [[label per track in frame order]...]} with labels 'A'/'B' (A = cluster with lower median shirt L,
   i.e. the darker kit), aligned with the track file, ready for stitch_tracks.py --team_json.
"""
import argparse, json, time, collections
import cv2, numpy as np
from sklearn.cluster import KMeans
import safe_output

ap = argparse.ArgumentParser()
ap.add_argument('--tracks', required=True); ap.add_argument('--video', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--min_len', type=int, default=10)
safe_output.add_cli_args(ap)
a = ap.parse_args()
safe_output.configure_cli(a, [getattr(a, 'out', None)])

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
        return [np.nan] * 6
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 40, 30), (95, 255, 255))
    green = cv2.dilate(green, np.ones((3, 3), np.uint8))
    ok = green == 0
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2Lab)
    h, w = c.shape[:2]
    up = region_feat(lab, ok, int(.15 * h), max(int(.15 * h) + 1, int(.45 * h)), int(.25 * w), max(int(.25 * w) + 1, int(.75 * w)))
    lo = region_feat(lab, ok, int(.50 * h), max(int(.50 * h) + 1, int(.72 * h)), int(.25 * w), max(int(.25 * w) + 1, int(.75 * w)))
    return up + lo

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
# impute missing region features with column median
for c in range(X.shape[1]):
    col = X[:, c]; med = np.nanmedian(col); col[np.isnan(col)] = med
med_h = float(np.median(heights))
fit = np.array([m['n'] >= a.min_len and 0.6 * med_h <= m['h'] <= 1.6 * med_h for m in meta])
if fit.sum() < 4: fit = np.ones(len(meta), bool)
# Cluster on the shirt (upper-torso) Lab only: shorts colours vary more within a team and outlier kits
# (keepers/refs, strongly coloured shorts) otherwise capture one k-means cluster. Standard scaling.
S = X[:, :3]
mu, sd = S[fit].mean(0), S[fit].std(0); sd = np.where(sd > 1e-6, sd, 1.0)
Z = (S - mu) / sd
km = KMeans(n_clusters=2, n_init=20, random_state=0).fit(Z[fit])
lab = km.predict(Z)
shirtL = [np.median([X[k, 0] for k in range(len(X)) if lab[k] == c]) for c in (0, 1)]
dark = int(np.argmin(shirtL))
team_of = {meta[k]['tid']: ('A' if lab[k] == dark else 'B') for k in range(len(meta))}
teams = [[team_of[t['track_id']] for t in fr['tracks']] for fr in T['frames']]
el = time.perf_counter() - t0
json.dump(dict(teams=teams, track_team={str(k): v for k, v in team_of.items()}, n_tracks=len(tids), n_fit=int(fit.sum()),
               median_height=med_h, cluster_shirt_L=shirtL, runtime_s=round(el, 2)), safe_output.cli_open(a.out, 'w'))
cnt = collections.Counter(team_of.values())
print(f'{a.out}: {len(tids)} tracks ({int(fit.sum())} fitted), teams {dict(cnt)}, {el:.2f}s')
