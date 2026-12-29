#!/usr/bin/env python3
"""Evaluate kit / REF-GK generalisation on a lightweight 1-fps labelled JSON (or 5-fps eval_tracks GT).

python src/eval_kit_generalisation.py --tracks tracks_stitched.json --gt kit_labels.json [--iou 0.5]

Supported GT formats:
1) Lightweight 1-fps kit JSON (~150 boxes on a 30 s clip):
   {
     "frames": [
       {"win_frame": 60, "boxes": [{"bbox": [x1, y1, x2, y2], "label": "Team A"}, ...]},
       ...
     ]
   }
   Valid labels: any two outfield team names (e.g. "Red", "Yellow", "Team A", "Team B") plus
   official/goalkeeper labels ("REF/GK", "REF", "GK", "other").

2) Existing 5-fps player benchmark JSON (eval_tracks.py format):
   Automatically detected when top-level "players" list is present; uses --first/--step/--n_labels.
"""
import argparse
import collections
import json
import time
from scipy.optimize import linear_sum_assignment
from common import iou_matrix
import safe_output

REF_ALIASES = {'ref/gk', 'ref', 'gk', 'other', 'official', 'umpire', 'goalkeeper'}


def _norm_gt_label(raw):
    s = str(raw).strip()
    if s.lower() in REF_ALIASES:
        return 'REF/GK'
    return s


def _norm_pred_label(raw):
    s = str(raw or '').strip()
    if s.lower() in REF_ALIASES:
        return 'REF/GK'
    return s


def load_kit_gt(path, first=60, step=6, n_labels=150):
    G = json.load(open(path))
    by_wf = {}
    if isinstance(G.get('frames'), list):
        for fr in G['frames']:
            wf = int(fr['win_frame'])
            boxes = []
            for b in fr.get('boxes', []):
                boxes.append(dict(bbox=b['bbox'], label=_norm_gt_label(b['label']), player_id=b.get('player_id')))
            by_wf[wf] = boxes
    else:
        team = {p['id']: _norm_gt_label(p['team']) for p in G['players']}
        for v in G['frames'].values():
            k = int(v['k'])
            if k < 0 or k >= n_labels:
                continue
            wf = first + step * k
            boxes = []
            for pid, e in v['players'].items():
                if e.get('status') == 'box':
                    boxes.append(dict(bbox=e['bbox'], label=team[pid], player_id=pid))
            by_wf[wf] = boxes
    return by_wf


def evaluate_kit(track_file, gt_path, iou_thr=0.5, first=60, step=6, n_labels=150):
    t0 = time.perf_counter()
    gt_by_wf = load_kit_gt(gt_path, first=first, step=step, n_labels=n_labels)
    T = json.load(open(track_file))
    tr_by_wf = {f['win_frame']: f['tracks'] for f in T['frames']}

    pairs = []  # (gt_label, pred_label, track_id)
    tid_gt_labels = collections.defaultdict(set)
    n_gt = 0
    for wf, gboxes in sorted(gt_by_wf.items()):
        n_gt += len(gboxes)
        trks = tr_by_wf.get(wf, [])
        if not gboxes or not trks:
            continue
        M = iou_matrix([g['bbox'] for g in gboxes], [t['bbox'] for t in trks])
        ri, ci = linear_sum_assignment(-M)
        for r, c in zip(ri, ci):
            if M[r, c] >= iou_thr:
                gl = gboxes[r]['label']
                pl = _norm_pred_label(trks[c].get('team', 'unknown'))
                tid = trks[c]['track_id']
                pairs.append((gl, pl, tid))
                tid_gt_labels[tid].add(gl)

    # Optimal bijection between unsupervised outfield team labels (A/B) and GT outfield labels
    gt_outfield = sorted({gl for gl, _, _ in pairs if gl != 'REF/GK'})
    pred_outfield = sorted({pl for _, pl, _ in pairs if pl != 'REF/GK'})
    mapping = {'REF/GK': 'REF/GK'}
    if gt_outfield and pred_outfield:
        mat = [[sum(1 for gl, pl, _ in pairs if gl == g and pl == p) for p in pred_outfield] for g in gt_outfield]
        import numpy as np
        ri, ci = linear_sum_assignment(-np.array(mat))
        for r, c in zip(ri, ci):
            mapping[pred_outfield[c]] = gt_outfield[r]

    correct = sum(1 for gl, pl, _ in pairs if mapping.get(pl, pl) == gl)
    outfield_pairs = [(gl, pl) for gl, pl, _ in pairs if gl != 'REF/GK']
    outfield_correct = sum(1 for gl, pl in outfield_pairs if mapping.get(pl, pl) == gl)

    ref_tp = sum(1 for gl, pl, _ in pairs if gl == 'REF/GK' and pl == 'REF/GK')
    ref_fp = sum(1 for gl, pl, _ in pairs if gl != 'REF/GK' and pl == 'REF/GK')
    ref_fn = sum(1 for gl, pl, _ in pairs if gl == 'REF/GK' and pl != 'REF/GK')
    ref_prec = (ref_tp / (ref_tp + ref_fp)) if (ref_tp + ref_fp) > 0 else None
    ref_rec = (ref_tp / (ref_tp + ref_fn)) if (ref_tp + ref_fn) > 0 else None

    cross_coll = sum(1 for tid, gls in tid_gt_labels.items() if len(gls) >= 2)
    el = time.perf_counter() - t0
    return dict(
        name=T.get('name', track_file),
        gt_boxes=n_gt,
        matched_boxes=len(pairs),
        label_mapping=mapping,
        team_accuracy_pct=round(100.0 * correct / max(1, len(pairs)), 2),
        outfield_accuracy_pct=round(100.0 * outfield_correct / max(1, len(outfield_pairs)), 2),
        ref_gk_tp=ref_tp,
        ref_gk_fp=ref_fp,
        ref_gk_fn=ref_fn,
        ref_gk_precision=round(ref_prec, 4) if ref_prec is not None else None,
        ref_gk_recall=round(ref_rec, 4) if ref_rec is not None else None,
        cross_team_collisions=cross_coll,
        runtime_ms=round(el * 1000.0, 2),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tracks', required=True)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--iou', type=float, default=0.5)
    ap.add_argument('--first', type=int, default=60)
    ap.add_argument('--step', type=int, default=6)
    ap.add_argument('--n_labels', type=int, default=150)
    ap.add_argument('--json', default=None)
    safe_output.add_cli_args(ap)
    a = ap.parse_args()
    safe_output.configure_cli(a, [getattr(a, 'json', None)])

    res = evaluate_kit(a.tracks, a.gt, a.iou, a.first, a.step, a.n_labels)
    print(f"{res['name']}: matched {res['matched_boxes']}/{res['gt_boxes']}  "
          f"team_acc {res['team_accuracy_pct']:.2f}% (outfield {res['outfield_accuracy_pct']:.2f}%)  "
          f"REF/GK tp={res['ref_gk_tp']} fp={res['ref_gk_fp']} fn={res['ref_gk_fn']} "
          f"(P={res['ref_gk_precision']} R={res['ref_gk_recall']})  "
          f"cross_coll {res['cross_team_collisions']}  ({res['runtime_ms']:.1f} ms)")
    if a.json:
        json.dump(res, safe_output.cli_open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
