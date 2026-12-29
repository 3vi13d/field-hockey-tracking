import json, pickle, sys
from collections import defaultdict
import cv2
from rapidocr_onnxruntime import RapidOCR

ROOT = sys.argv[1]
OUT = sys.argv[2]
ocr = RapidOCR(use_angle_cls=False)
G = json.load(open(f'{ROOT}/v6_6/work/digit_geometry.json'))
geom_pieces = set(r['piece'] for r in G)
OCR = json.load(open(f'{ROOT}/v4/ocr_A_reads_every_frame.json'))
base = pickle.load(open(f'{ROOT}/v6_1k/work/v6_1k_drawn.pkl', 'rb'))
T = json.load(open(f'{ROOT}/v5/tracks_cleaned_v5.json'))
boxes = {}
for f in T['frames']:
    for t in f['tracks']:
        boxes[(f['win_frame'], t['track_id'])] = t['bbox']

jobs = []
missing_pieces = []
for i, nm in base['names'].items():
    if nm not in (None, ''):
        continue
    p = base['pieces'][i]
    by = defaultdict(list)
    for fi in p['frames']:
        rec = OCR.get(f"{fi}:{p['tid']}")
        if not rec:
            continue
        for txt, cf in rec.get('reads') or []:
            s = str(txt)
            if s.isdigit() and len(s) == 1 and float(cf) >= 0.95:
                by[s].append((fi, float(cf)))
    hit = False
    for s, rows in by.items():
        frames = sorted({fi for fi, cf in rows})
        if len(frames) >= 2 and i not in geom_pieces:
            hit = True
            seen = set()
            for fi, cf in rows:
                if fi in seen:
                    continue
                seen.add(fi)
                jobs.append((i, p['tid'], fi, s, cf))
    if hit:
        missing_pieces.append(i)

need = sorted({j[2] for j in jobs})
video = f'{ROOT}/_pipeline/' + ('tam_vs_delnorte_q2.mp4' if 'delnorte' in ROOT else 'tam_vs_mc_q1.mp4')
import os
if not os.path.exists(video):
    vids = [x for x in os.listdir(f'{ROOT}/_pipeline') if x.endswith('.mp4')]
    video = f'{ROOT}/_pipeline/' + vids[0]
cap = cv2.VideoCapture(video)
frames = {}
want = set(need)
fi = 0
last = max(need) if need else -1
while fi <= last:
    ok, img = cap.read()
    if not ok:
        break
    if fi in want:
        frames[fi] = img
    fi += 1
cap.release()

out = []
for piece, tid, fi, digit, cf in jobs:
    bb = boxes.get((fi, tid))
    img = frames.get(fi)
    rec = {'piece': piece, 'tid': tid, 'frame': fi, 'digit': digit, 'cf': round(cf, 3), 'geom': None}
    if bb is None or img is None:
        out.append(rec)
        continue
    x1, y1, x2, y2 = bb
    h = y2 - y1
    w = x2 - x1
    a = max(0, int(y1)); b = min(img.shape[0], int(y1 + 0.62 * h))
    c = max(0, int(x1 - 0.15 * w)); d = min(img.shape[1], int(x2 + 0.15 * w))
    crop = img[a:b, c:d]
    if crop.size == 0 or w <= 1:
        out.append(rec)
        continue
    big = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    res, _ = ocr(big, use_det=True, use_cls=False, use_rec=True)
    best = None
    for item in (res or []):
        pts, txt, conf = item
        if str(txt) != digit:
            continue
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        bw = max(xs) - min(xs); bh = max(ys) - min(ys)
        if bh <= 1:
            continue
        player_left = (x1 - c) * 3
        player_right = (x2 - c) * 3
        pw = player_right - player_left
        cx = (min(xs) + max(xs)) / 2
        rel = (cx - player_left) / pw if pw else None
        feat = {
            'aspect': round(bw / bh, 3),
            'width_ratio': round(bw / pw, 3) if pw else None,
            'rel_cx': None if rel is None else round(rel, 3),
            'det_cf': round(float(conf), 3),
        }
        if best is None or feat['det_cf'] > best['det_cf']:
            best = feat
    rec['geom'] = best
    out.append(rec)

json.dump({'missing_pieces': missing_pieces, 'rows': out, 'video': video}, open(OUT, 'w'))
print('pieces', len(missing_pieces), 'jobs', len(jobs), 'with geom', sum(1 for r in out if r['geom']), 'video', video)

