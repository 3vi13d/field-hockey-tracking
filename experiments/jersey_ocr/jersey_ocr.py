#!/usr/bin/env python3
"""Local jersey-number OCR on tracklets (RapidOCR / PP-OCRv4 ONNX on CPU). Local only, no external calls.

python jersey_ocr.py --tracks tracks.json --video clip.mp4 --out ocr_tracks.json [--k 12] [--min_h 55]

Per tracklet:
 1. Candidate boxes: height >= min_h, not clipped at the frame edges, conf >= 0.30.
 2. Crop = full player box widened by 15% each side (numbers sit on the back or front of the shirt; a tight torso
    crop cuts digits when the player turns). Sharpness = variance of Laplacian on the grayscale crop.
 3. Top-K sharpest crops, at most one per 6 frames, are upscaled 3x (bicubic). Each is read twice by RapidOCR
    (detection + recognition): original colours and inverted (helps light digits on dark shirts).
 4. A reading counts only if the recognised text is 1-2 digits (1..99) with recognition score >= --min_score.
 5. Tracklet number = confidence-weighted majority vote; accepted only if it has >= --min_votes readings and
    >= --min_share of the total vote weight (otherwise the tracklet abstains).
"""
import argparse, json, time, collections, re
import cv2, numpy as np
from rapidocr_onnxruntime import RapidOCR

ap = argparse.ArgumentParser()
ap.add_argument('--tracks', required=True); ap.add_argument('--video', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--k', type=int, default=12)
ap.add_argument('--min_h', type=float, default=55)
ap.add_argument('--min_score', type=float, default=0.5)
ap.add_argument('--min_votes', type=int, default=2)
ap.add_argument('--min_share', type=float, default=0.5)
ap.add_argument('--scale', type=float, default=3.0)
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--save_crops', default=None, help='optional dir to save the sampled crops (jpg)')
a = ap.parse_args()

T = json.load(open(a.tracks))
by = {f['win_frame']: f['tracks'] for f in T['frames']}
t0 = time.perf_counter()
cap = cv2.VideoCapture(a.video)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cands = collections.defaultdict(list)  # tid -> [(sharpness, frame, crop)]
i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    for t in by.get(i, []):
        x1, y1, x2, y2 = t['bbox']
        h = y2 - y1; w = x2 - x1
        if h < a.min_h or t.get('conf', 1) < 0.30: continue
        if x1 <= 2 or y1 <= 2 or x2 >= W - 2 or y2 >= H - 2: continue
        xa, xb = max(0, int(x1 - 0.15 * w)), min(W, int(x2 + 0.15 * w))
        ya, yb = max(0, int(y1)), min(H, int(y2))
        c = f[ya:yb, xa:xb]
        if c.size == 0: continue
        s = float(cv2.Laplacian(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        cands[t['track_id']].append((s, i, c.copy(), h))
    i += 1
cap.release()
t_extract = time.perf_counter() - t0

ocr = RapidOCR(intra_op_num_threads=a.threads, inter_op_num_threads=1)
t1 = time.perf_counter()
out = {}; n_calls = 0
num_re = re.compile(r'^\d{1,2}$')
for tid, L in cands.items():
    L.sort(key=lambda x: -x[0])
    picked = []
    for s, fr, c, h in L:
        if all(abs(fr - p[1]) >= 6 for p in picked):
            picked.append((s, fr, c, h))
        if len(picked) >= a.k: break
    reads = []
    for s, fr, c, h in picked:
        up = cv2.resize(c, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_CUBIC)
        for variant, img in (('orig', up), ('inv', 255 - up)):
            res, _ = ocr(img); n_calls += 1
            for item in res or []:
                txt, score = item[1], float(item[2])
                txt = txt.strip().replace(' ', '')
                if num_re.match(txt) and 1 <= int(txt) <= 99 and score >= a.min_score:
                    reads.append(dict(frame=int(fr), variant=variant, num=int(txt), score=round(score, 3), sharp=round(s, 1)))
        if a.save_crops:
            cv2.imwrite(f'{a.save_crops}/t{tid}_f{fr}.jpg', up)
    votes = collections.defaultdict(float); cnt = collections.Counter()
    for r in reads:
        votes[r['num']] += r['score']; cnt[r['num']] += 1
    pred, share, nv = None, 0.0, 0
    if votes:
        best = max(votes, key=votes.get)
        share = votes[best] / sum(votes.values()); nv = cnt[best]
        if nv >= a.min_votes and share >= a.min_share:
            pred = int(best)
    out[str(tid)] = dict(pred=pred, votes=nv, share=round(share, 3), n_crops=len(picked),
                         median_h=round(float(np.median([x[3] for x in L])), 1),
                         tally={str(k): v for k, v in cnt.items()}, reads=reads)
t_ocr = time.perf_counter() - t1
json.dump(dict(tracks=a.tracks, video=a.video, params=vars(a), tracklets=out, n_tracklets=len(cands), ocr_calls=n_calls,
               extract_s=round(t_extract, 2), ocr_s=round(t_ocr, 2), runtime_s=round(time.perf_counter() - t0, 2)), open(a.out, 'w'))
npred = sum(1 for v in out.values() if v['pred'] is not None)
print(f'{a.out}: {len(cands)} tracklets, {npred} with a number, {n_calls} OCR calls, extract {t_extract:.1f}s, ocr {t_ocr:.1f}s, total {time.perf_counter() - t0:.1f}s')
