#!/usr/bin/env python3
"""Per-frame green-turf pitch mask and off-field box filter.

python pitch_mask.py --tracks tracks.json --video clip.mp4 --out tracks_onfield.json [--margin 0.35] [--min_on 0.5]

For every frame:
 1. Turf pixels: HSV hue 30-95, saturation >= 40, value >= 30. Close with a 25 px kernel (bridges painted lines and
    players), keep the largest connected component, and fill its holes.
 2. The pitch region is extended upward by margin x (median box height in that frame), so players whose feet are on the
    far sideline or just beyond it, and boxes whose bottom edge sits slightly above the feet, are kept.
 3. A box is on-field if its bottom-centre foot point (middle of the bottom edge) lies inside that extended region.
A track is off-field if fewer than min_on of its boxes are on-field; all boxes of off-field tracks are removed, and
off-field boxes of on-field tracks are removed too. Output keeps the input format.
"""
import argparse, json, collections, time
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--tracks', required=True); ap.add_argument('--video', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--margin', type=float, default=0.35)
ap.add_argument('--min_on', type=float, default=0.5)
ap.add_argument('--stats', default=None)
a = ap.parse_args()

def pitch_region(f, up):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    g = cv2.inRange(hsv, (30, 40, 30), (95, 255, 255))
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g)
    if n <= 1: return np.ones(g.shape, np.uint8)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = (lab == k).astype(np.uint8)
    ff = m.copy(); mask = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 1)
    m = m | (1 - ff)
    if up > 0:  # extend upward only: a pixel is inside if any mask pixel up to up rows below it is inside
        ext = m.copy()
        for d in range(1, up + 1):
            ext[:-d] |= m[d:]
        m = ext
    return m

T = json.load(open(a.tracks))
t0 = time.perf_counter()
cap = cv2.VideoCapture(a.video)
onfield = {}
i = 0
frames = {f['win_frame']: f for f in T['frames']}
while True:
    ok, f = cap.read()
    if not ok: break
    fr = frames.get(i)
    if fr and fr['tracks']:
        hs = [t['bbox'][3] - t['bbox'][1] for t in fr['tracks']]
        up = int(round(a.margin * float(np.median(hs))))
        m = pitch_region(f, up)
        H, W = m.shape
        for j, t in enumerate(fr['tracks']):
            x1, y1, x2, y2 = t['bbox']
            fx = int(round((x1 + x2) / 2)); fy = int(round(y2))
            fx = min(max(fx, 0), W - 1); fy = min(max(fy, 0), H - 1)
            onfield[(i, j)] = bool(m[fy, fx])
    i += 1
cap.release()

trk_on = collections.defaultdict(list)
for fr in T['frames']:
    for j, t in enumerate(fr['tracks']):
        trk_on[t['track_id']].append(onfield.get((fr['win_frame'], j), True))
off_tracks = sorted(t for t, L in trk_on.items() if np.mean(L) < a.min_on)
off_set = set(off_tracks)
out = dict(T); out['frames'] = []
removed_boxes = 0; total_boxes = 0; removed_on_onfield_tracks = 0
for fr in T['frames']:
    keep = []
    for j, t in enumerate(fr['tracks']):
        total_boxes += 1
        on = onfield.get((fr['win_frame'], j), True)
        if t['track_id'] in off_set or not on:
            removed_boxes += 1
            if t['track_id'] not in off_set: removed_on_onfield_tracks += 1
            continue
        keep.append(t)
    out['frames'].append(dict(fr, tracks=keep))
json.dump(out, open(a.out, 'w'))
st = dict(total_boxes=total_boxes, removed_boxes=removed_boxes, off_field_tracks=off_tracks,
          removed_boxes_on_onfield_tracks=removed_on_onfield_tracks, margin=a.margin, min_on=a.min_on,
          runtime_s=round(time.perf_counter() - t0, 2))
if a.stats: json.dump(st, open(a.stats, 'w'), indent=1)
print(a.out, json.dumps(st))
