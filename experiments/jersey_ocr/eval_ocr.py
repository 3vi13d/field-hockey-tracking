#!/usr/bin/env python3
"""Score jersey_ocr.py tracklet predictions against labelled jersey numbers.

python experiments/jersey_ocr/eval_ocr.py --labels clip_labels.json --tracks tracks.json --ocr ocr_tracks.json [--name clip1]

A tracklet is assigned to the labelled player it matches (IoU >= 0.5) on the most label frames.
Label frame k maps to video frame 60 + 6k (labels at 5 fps inside the 30 s window).
Only labelled players with a recorded shirt number count toward precision and recall.
"""
import argparse, json, os, sys, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
from common import iou_matrix

ap = argparse.ArgumentParser()
ap.add_argument('--labels', required=True); ap.add_argument('--tracks', required=True); ap.add_argument('--ocr', required=True)
ap.add_argument('--name', default='clip'); ap.add_argument('--json', default=None)
a = ap.parse_args()

FIRST, STEP, NLAB = 60, 6, 150
g = json.load(open(a.labels)); players = {p['id']: p for p in g['players']}
fr = {int(v['k']): v for v in g['frames'].values()}
by = {f['win_frame']: f['tracks'] for f in json.load(open(a.tracks))['frames']}
O = json.load(open(a.ocr)); TL = O['tracklets']
hit = collections.defaultdict(collections.Counter); gth = collections.defaultdict(list)
for k in range(NLAB):
    i = FIRST + STEP * k; tr = by.get(i, [])
    ps = [p for p, e in fr[k]['players'].items() if e.get('status') == 'box']
    for p in ps:
        gth[p].append(fr[k]['players'][p]['bbox'][3] - fr[k]['players'][p]['bbox'][1])
    if not ps or not tr:
        continue
    M = iou_matrix([fr[k]['players'][p]['bbox'] for p in ps], [t['bbox'] for t in tr])
    for r_, p in enumerate(ps):
        j = int(M[r_].argmax())
        if M[r_, j] >= 0.5:
            hit[tr[j]['track_id']][p] += 1

rows = {}
for p, meta in players.items():
    num = meta.get('shirt_number')
    num = int(num) if num not in (None, '') else None
    tids = [t for t, c in hit.items() if c.most_common(1)[0][0] == p]
    preds = [(t, TL.get(str(t), {}).get('pred')) for t in sorted(tids)]
    npred = sum(1 for t, pr in preds if pr is not None)
    corr = sum(1 for t, pr in preds if num is not None and pr == num)
    wrong = sum(1 for t, pr in preds if pr is not None and (num is None or pr != num))
    rows[p] = dict(number=num, tracklets=len(tids), predicted=npred, correct=corr, wrong=wrong, abstained=len(tids) - npred,
                   precision=round(corr / npred, 3) if npred and num is not None else None,
                   recall=round(corr / len(tids), 3) if tids and num is not None else None,
                   median_label_box_h=round(float(sorted(gth[p])[len(gth[p]) // 2]), 1) if gth[p] else None,
                   predictions=preds)

numbered = [r for r in rows.values() if r['number'] is not None]
tt = sum(r['tracklets'] for r in numbered); tp = sum(r['predicted'] for r in numbered); tc = sum(r['correct'] for r in numbered)
unmatched = [t for t in TL if int(t) not in hit]
res = dict(name=a.name, players=rows, runtime_s=O.get('runtime_s'), n_tracklets_ocr=O.get('n_tracklets'),
           numbered_player_tracklets=tt, predicted=tp, correct=tc, wrong=tp - tc,
           precision=round(tc / tp, 3) if tp else None, recall=round(tc / tt, 3) if tt else None,
           non_labelled_tracklets=len(unmatched), non_labelled_tracklets_with_number=sum(1 for t in unmatched if TL[t]['pred'] is not None))
print(f"== {a.name}: runtime {res['runtime_s']}s, OCR tracklets {res['n_tracklets_ocr']}, "
      f"non-labelled tracklets {len(unmatched)} ({res['non_labelled_tracklets_with_number']} with a number)")
for p, r in rows.items():
    print(f"  {p} #{r['number']}: tracklets {r['tracklets']}, predicted {r['predicted']}, correct {r['correct']}, wrong {r['wrong']}, "
          f"abstained {r['abstained']}, precision {r['precision']}, recall {r['recall']}, median label box height {r['median_label_box_h']}")
print(f"  numbered players total: tracklets {tt}, predicted {tp}, correct {tc}, precision {res['precision']}, recall {res['recall']}")
if a.json:
    json.dump(res, open(a.json, 'w'), indent=1)
