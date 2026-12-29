#!/usr/bin/env python3
"""Score a tracker output against labelled player ground truth.

python src/eval_tracks.py tracks.json --gt labels.json [--first 60 --step 6 --n_labels 150] [--thr 0.5]

Track file: {"name": ..., "runtime_s": ..., "n_frames": ..., "frames": [{"win_frame": i,
  "tracks": [{"track_id": ..., "bbox": [x1, y1, x2, y2], "conf": ...}, ...]}, ...]}  (every video frame)

Label file: {"players": [{"id": "P1", "team": "Team A", "shirt_number": "7"}, ...],
  "frames": {"<any key>": {"k": 0, "players": {"P1": {"status": "box", "bbox": [x1, y1, x2, y2]}, ...}}, ...}}
Label frame k maps to video frame first + step * k (defaults: first 60, step 6, 150 label frames).

Matching: per label frame, Hungarian assignment (max total IoU) between the GT player boxes present
and the tracker boxes; a pair counts only if IoU >= thr (default 0.5).
ID switch: matched track_id differs from the track_id of the same player's previous matched frame
(unmatched frames and off-screen gaps are skipped, they are not switches by themselves).
Dominant-ID share: share of a player's GT boxes matched to that player's most frequent track_id.
Collisions: track_ids matched to >= 2 different GT players anywhere in the clip; cross-team if those
players belong to different teams, else same-team.
"""
import argparse, json, collections
import numpy as np
from scipy.optimize import linear_sum_assignment
from common import iou_matrix
import safe_output


def load_gt(path):
    G = json.load(open(path))
    team = {p['id']: p['team'] for p in G['players']}
    num = {p['id']: p.get('shirt_number') for p in G['players']}
    gt = {}
    for v in G['frames'].values():
        gt[v['k']] = {p: e['bbox'] for p, e in v['players'].items() if e.get('status') == 'box'}
    return gt, team, num


def label_frames(track_file, first, step, n_labels):
    T = json.load(open(track_file))
    by = {f['win_frame']: f['tracks'] for f in T['frames']}
    return T, {k: by.get(first + step * k, []) for k in range(n_labels)}


def match_frame(gtb, trk, thr):
    out = {}
    if not gtb or not trk:
        return out
    pids = list(gtb)
    M = iou_matrix([gtb[p] for p in pids], [t['bbox'] for t in trk])
    ri, ci = linear_sum_assignment(-M)
    for r, c in zip(ri, ci):
        if M[r, c] >= thr:
            out[pids[r]] = (trk[c]['track_id'], float(M[r, c]), c)
    return out


def evaluate(track_file, gt_path, thr=0.5, keep_conf=0.0, first=60, step=6, n_labels=150,
             k_lo=0, k_hi=None, blink_max_gap=5, dropout_iou=0.1):
    gt, team, num = load_gt(gt_path)
    T, LF = label_frames(track_file, first, step, n_labels)
    k_end = n_labels if k_hi is None else min(n_labels, k_hi)
    players = sorted(team)
    seq = {p: [] for p in players}  # (k, tid or None, best_iou)
    for k in range(k_lo, k_end):
        trk = [t for t in LF[k] if t.get('conf', 1.0) >= keep_conf]
        gtb = gt.get(k, {})
        m = match_frame(gtb, trk, thr)
        tboxes = [t['bbox'] for t in trk]
        for p, box in gtb.items():
            if p in m:
                seq[p].append((k, m[p][0], m[p][1]))
            else:
                biou = float(np.max(iou_matrix([box], tboxes)[0])) if tboxes else 0.0
                seq[p].append((k, None, biou))
    per = {}
    tid_players = collections.defaultdict(set)
    for p in players:
        s = seq[p]
        matched = [(k, t) for k, t, _ in s if t is not None]
        sw, events = 0, []
        for (k0, a), (k1, b) in zip(matched, matched[1:]):
            if a != b:
                sw += 1
                events.append(dict(k=k1, prev_k=k0, frm=a, to=b, gap=k1 - k0 - 1))
        blinks = single_blinks = dropouts = dropout_blinks = 0
        for idx, (k, tid, biou) in enumerate(s):
            if tid is not None:
                continue
            prev_k = next((s[j][0] for j in range(idx - 1, -1, -1) if s[j][1] is not None), None)
            next_k = next((s[j][0] for j in range(idx + 1, len(s)) if s[j][1] is not None), None)
            is_short = prev_k is not None and next_k is not None and (next_k - prev_k - 1) <= blink_max_gap
            if is_short:
                blinks += 1
                if next_k - prev_k - 1 == 1:
                    single_blinks += 1
            if biou < dropout_iou:
                dropouts += 1
                if is_short:
                    dropout_blinks += 1
        cnt = collections.Counter(t for _, t in matched)
        dom, domn = (cnt.most_common(1)[0] if cnt else (None, 0))
        for t in cnt:
            tid_players[t].add(p)
        per[p] = dict(team=team[p], shirt=num[p], gt_boxes=len(s), matched=len(matched),
                      unmatched_k=[k for k, t, _ in s if t is None], id_switches=sw, switch_events=events,
                      blinks=blinks, single_frame_blinks=single_blinks, dropouts=dropouts, dropout_blinks=dropout_blinks,
                      n_ids=len(cnt), dominant_id=dom, dominant_cov=round(100.0 * domn / max(1, len(s)), 1),
                      id_counts={str(a): b for a, b in cnt.most_common()})
    coll = []
    for t, ps in tid_players.items():
        if len(ps) >= 2:
            teams = {team[p] for p in ps}
            coll.append(dict(track_id=t, players=sorted(ps), kind='cross-team' if len(teams) > 1 else 'same-team'))
    tg = sum(v['gt_boxes'] for v in per.values())
    tm = sum(v['matched'] for v in per.values())
    rt = T.get('runtime_s')
    return dict(name=T.get('name', track_file), file=track_file, iou_thr=thr, keep_conf=keep_conf,
                gt_boxes=tg, matched=tm, matched_pct=round(100.0 * tm / max(1, tg), 1),
                id_switches=sum(v['id_switches'] for v in per.values()),
                blinks=sum(v['blinks'] for v in per.values()),
                single_frame_blinks=sum(v['single_frame_blinks'] for v in per.values()),
                dropouts=sum(v['dropouts'] for v in per.values()),
                dropout_blinks=sum(v['dropout_blinks'] for v in per.values()),
                dominant_cov=round(sum(v['dominant_cov'] * v['gt_boxes'] for v in per.values()) / max(1, tg), 1),
                dominant_cov_mean_players=round(float(np.mean([v['dominant_cov'] for v in per.values()])), 1),
                collisions_cross_team=sum(c['kind'] == 'cross-team' for c in coll),
                collisions_same_team=sum(c['kind'] == 'same-team' for c in coll),
                collisions=coll, runtime_s=rt,
                fps=round(T['n_frames'] / rt, 2) if rt and T.get('n_frames') else None, per_player=per)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tracks', nargs='+')
    ap.add_argument('--gt', required=True, help='ground-truth label file')
    ap.add_argument('--first', type=int, default=60, help='video frame of label frame k=0')
    ap.add_argument('--step', type=int, default=6, help='video frames between label frames')
    ap.add_argument('--n_labels', type=int, default=150)
    ap.add_argument('--thr', type=float, default=0.5)
    ap.add_argument('--keep_conf', type=float, default=0.0)
    ap.add_argument('--k_lo', type=int, default=0)
    ap.add_argument('--k_hi', type=int, default=None)
    ap.add_argument('--json', default=None, help='write full results to this JSON file')
    safe_output.add_cli_args(ap)
    a = ap.parse_args()
    safe_output.configure_cli(a, [getattr(a, 'json', None)])
    out = []
    for f in a.tracks:
        r = evaluate(f, a.gt, a.thr, a.keep_conf, a.first, a.step, a.n_labels, k_lo=a.k_lo, k_hi=a.k_hi)
        out.append(r)
        print(f"{r['name']}: matched {r['matched']}/{r['gt_boxes']}  swaps {r['id_switches']}  blinks {r['blinks']} (dropouts {r['dropouts']})  dom {r['dominant_cov']}%  "
              f"collisions cross {r['collisions_cross_team']} same {r['collisions_same_team']}  runtime {r['runtime_s']}s")
        for p, v in r['per_player'].items():
            print(f"   {p} {v['team']} #{v['shirt']}: matched {v['matched']}/{v['gt_boxes']} swaps {v['id_switches']} "
                  f"ids {v['n_ids']} dom {v['dominant_cov']}%  {v['id_counts']}")
    if a.json:
        json.dump(out, safe_output.cli_open(a.json, 'w'), indent=1)
