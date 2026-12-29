#!/usr/bin/env python3
"""Per-frame green-turf pitch mask, static boundary-object filter, and off-field box filter.

python pitch_mask.py --tracks tracks.json --video clip.mp4 --out tracks_onfield.json \
    [--margin 0.20] [--min_on 0.5] [--static_boundary_turf 0.35] [--static_boundary_span 25.0]

For every frame:
 1. Turf pixels: HSV hue 30-95, saturation >= 40, value >= 30. Close with a 25 px kernel (bridges painted lines and
    players), keep the largest connected component, and fill its holes.
 2. The pitch region is extended upward by margin x (median box height in that frame), so players whose feet are on the
    far sideline or just beyond it, and boxes whose bottom edge sits slightly above the feet, are kept.
 3. A box is on-field if its bottom-centre foot point (middle of the bottom edge) lies inside that extended region.
A track is off-field if fewer than min_on of its boxes are on-field. In addition, a track is dropped as a static
off-pitch boundary object (such as trackside equipment whose box dips slightly onto the turf) if it has at least
static_boundary_min_len observations, its median box overlap with the raw unextended turf mask is below
static_boundary_turf, and its total centre displacement span across the clip is below static_boundary_span px.
Output keeps the input format.
"""
import argparse, json, collections, time
import cv2, numpy as np
import safe_output

ap = argparse.ArgumentParser()
ap.add_argument('--tracks', required=True); ap.add_argument('--video', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--margin', type=float, default=0.20)
ap.add_argument('--min_on', type=float, default=0.5)
ap.add_argument('--static_boundary_turf', type=float, default=0.35,
                help='max median raw-turf overlap for a stationary boundary object to be dropped')
ap.add_argument('--static_boundary_span', type=float, default=25.0,
                help='max total centre displacement (px) for a stationary boundary object to be dropped')
ap.add_argument('--static_boundary_min_len', type=int, default=20,
                help='min track length for static boundary-object check (0 disables)')
ap.add_argument('--min_track_turf', type=float, default=0.0,
                help='drop any track whose median raw-turf box overlap is below this (0 disables)')
ap.add_argument('--stats', default=None)
safe_output.add_cli_args(ap)
a = ap.parse_args()
safe_output.configure_cli(a, [getattr(a, 'out', None), getattr(a, 'stats', None)])

def pitch_region(f, up):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    g = cv2.inRange(hsv, (30, 40, 30), (95, 255, 255))
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g)
    if n <= 1:
        ones = np.ones(g.shape, np.uint8)
        return ones, ones
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m_raw = (lab == k).astype(np.uint8)
    ff = m_raw.copy(); mask = np.zeros((m_raw.shape[0] + 2, m_raw.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 1)
    m_raw = m_raw | (1 - ff)
    m_ext = m_raw
    if up > 0:  # extend upward only: a pixel is inside if any mask pixel up to up rows below it is inside
        ext = m_raw.copy()
        for d in range(1, up + 1):
            ext[:-d] |= m_raw[d:]
        m_ext = ext
    return m_raw, m_ext

T = json.load(open(a.tracks))
t0 = time.perf_counter()
cap = cv2.VideoCapture(a.video)
onfield = {}
trk_turf = collections.defaultdict(list)
box_turf = {}
trk_pos = collections.defaultdict(list)
i = 0
frames = {f['win_frame']: f for f in T['frames']}
while True:
    ok, f = cap.read()
    if not ok: break
    fr = frames.get(i)
    if fr and fr['tracks']:
        hs = [t['bbox'][3] - t['bbox'][1] for t in fr['tracks']]
        up = int(round(a.margin * float(np.median(hs))))
        m_raw, m_ext = pitch_region(f, up)
        H, W = m_ext.shape
        for j, t in enumerate(fr['tracks']):
            x1, y1, x2, y2 = t['bbox']
            fx = int(round((x1 + x2) / 2)); fy = int(round(y2))
            fx = min(max(fx, 0), W - 1); fy = min(max(fy, 0), H - 1)
            onfield[(i, j)] = bool(m_ext[fy, fx])
            bx = m_raw[max(0, int(round(y1))):min(H, int(round(y2))),
                       max(0, int(round(x1))):min(W, int(round(x2)))]
            trk_turf[t['track_id']].append(float(bx.mean()) if bx.size else 0.0)
            box_turf[(i, j)] = float(bx.mean()) if bx.size else 0.0
            trk_pos[t['track_id']].append(((x1 + x2) * 0.5, (y1 + y2) * 0.5))
    i += 1
cap.release()

trk_on = collections.defaultdict(list)
for fr in T['frames']:
    for j, t in enumerate(fr['tracks']):
        trk_on[t['track_id']].append(onfield.get((fr['win_frame'], j), True))
off_tracks = sorted(t for t, L in trk_on.items() if np.mean(L) < a.min_on)
static_boundary_tracks = []
if a.static_boundary_min_len > 0:
    for tid, pos in sorted(trk_pos.items()):
        if tid in off_tracks or len(pos) < a.static_boundary_min_len:
            continue
        xs = [p[0] for p in pos]; ys = [p[1] for p in pos]
        span = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))
        med_tf = float(np.median(trk_turf[tid])) if trk_turf[tid] else 1.0
        if med_tf < a.static_boundary_turf and span < a.static_boundary_span:
            static_boundary_tracks.append(tid)
low_turf_tracks = []
if a.min_track_turf > 0:
    for tid, tfs in sorted(trk_turf.items()):
        if tid in off_tracks or tid in static_boundary_tracks or not tfs:
            continue
        if float(np.median(tfs)) < a.min_track_turf:
            low_turf_tracks.append(tid)
off_set = set(off_tracks) | set(static_boundary_tracks) | set(low_turf_tracks)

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
        if (fr['win_frame'], j) in box_turf:
            t = dict(t, turf=box_turf[(fr['win_frame'], j)])
        keep.append(t)
    out['frames'].append(dict(fr, tracks=keep))
json.dump(out, safe_output.cli_open(a.out, 'w'))
st = dict(total_boxes=total_boxes, removed_boxes=removed_boxes, off_field_tracks=off_tracks,
          static_boundary_tracks=static_boundary_tracks, low_turf_tracks=low_turf_tracks,
          removed_boxes_on_onfield_tracks=removed_on_onfield_tracks, margin=a.margin, min_on=a.min_on,
          static_boundary_turf=a.static_boundary_turf, static_boundary_span=a.static_boundary_span,
          min_track_turf=a.min_track_turf,
          runtime_s=round(time.perf_counter() - t0, 2))
if a.stats: json.dump(st, safe_output.cli_open(a.stats, 'w'), indent=1)
print(a.out, json.dumps(st))
