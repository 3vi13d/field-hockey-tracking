#!/usr/bin/env python3
"""Categorize every remaining ID switch in a track file by root cause.

python src/swap_review.py --tracks tracks_stitched.json --gt labels.json [--json report.json]

Categories:
  - frame_edge_exit_reentry: player was near the image border before/after the switch
  - cross_team_crossing:     team label changed or a different-team/REF-GK track overlapped in the window
  - same_team_crossing:      a same-team track overlapped or passed within 0.6 box heights in the window
  - gap_fragmentation:       old ID ended and new ID started across a dropout gap with no crossing
  - concurrent_handoff:      both IDs co-existed on the switch frame (duplicate box / split handoff)

Additional per-event diagnostics:
  - eval_ambig_opp_passby:   True when the previous track is still on the GT box (IoU >= thr) at the
                             switch frame and an opposite-team track merely edged it out on IoU
                             (unlabeled-opponent pass-by ambiguity in partial-GT evaluation)
  - to_interpolated:         True when the newly matched box on the switch frame is interpolated
"""
import argparse
import collections
import json
import time
import numpy as np
from common import iou_matrix
from eval_tracks import evaluate, load_gt


def _near_edge(bbox, img_w, img_h, margin=40.0):
    x1, y1, x2, y2 = bbox
    return x1 <= margin or y1 <= margin or x2 >= (img_w - margin) or y2 >= (img_h - margin)


def _center_dist_norm(b1, b2):
    c1 = np.array([(b1[0] + b1[2]) * 0.5, (b1[1] + b1[3]) * 0.5])
    c2 = np.array([(b2[0] + b2[2]) * 0.5, (b2[1] + b2[3]) * 0.5])
    h = max(1.0, 0.5 * ((b1[3] - b1[1]) + (b2[3] - b2[1])))
    return float(np.linalg.norm(c1 - c2) / h)


def analyze_swaps(track_file, gt_path, first=60, step=6, n_labels=150, thr=0.5,
                  img_w=1920, img_h=1080, edge_margin=40.0, overlap_iou=0.20):
    t0 = time.perf_counter()
    ev = evaluate(track_file, gt_path, thr=thr, first=first, step=step, n_labels=n_labels)
    gt_boxes, _, _ = load_gt(gt_path)
    T = json.load(open(track_file))
    by_wf = {f['win_frame']: f['tracks'] for f in T['frames']}

    # Track lifespan and majority team per track_id
    tid_frames = collections.defaultdict(list)
    tid_team_cnt = collections.defaultdict(collections.Counter)
    for f in T['frames']:
        wf = f['win_frame']
        for tr in f['tracks']:
            tid = tr['track_id']
            tid_frames[tid].append(wf)
            if 'team' in tr:
                tid_team_cnt[tid][tr['team']] += 1
    tid_team = {tid: (cnt.most_common(1)[0][0] if cnt else 'unknown') for tid, cnt in tid_team_cnt.items()}
    tid_span = {tid: (min(fs), max(fs)) for tid, fs in tid_frames.items()}

    events = []
    counts = collections.Counter()
    for pid, pinfo in sorted(ev['per_player'].items()):
        for sw in pinfo['switch_events']:
            wf0 = first + step * sw['prev_k']
            wf1 = first + step * sw['k']
            frm, to = sw['frm'], sw['to']
            t_frm = tid_team.get(frm, 'unknown')
            t_to = tid_team.get(to, 'unknown')

            # Gather boxes in [wf0, wf1]
            edge_hit = False
            same_cross = False
            cross_cross = (t_frm != 'unknown' and t_to != 'unknown' and t_frm != t_to)
            concurrent = False

            for wf in range(wf0, wf1 + 1):
                trs = by_wf.get(wf, [])
                by_id = {tr['track_id']: tr for tr in trs}
                if frm in by_id and to in by_id:
                    concurrent = True
                for focus_id in (frm, to):
                    if focus_id not in by_id:
                        continue
                    fb = by_id[focus_id]['bbox']
                    ft = by_id[focus_id].get('team', tid_team.get(focus_id, 'unknown'))
                    if wf in (wf0, wf1) and _near_edge(fb, img_w, img_h, edge_margin):
                        edge_hit = True
                    for otr in trs:
                        oid = otr['track_id']
                        if oid == focus_id:
                            continue
                        iou = float(iou_matrix([fb], [otr['bbox']])[0][0])
                        if iou >= overlap_iou:
                            ot = otr.get('team', tid_team.get(oid, 'unknown'))
                            if ft != 'unknown' and ot != 'unknown' and ot != ft:
                                cross_cross = True
                            else:
                                same_cross = True

            frm_end = tid_span.get(frm, (wf0, wf0))[1]
            to_start = tid_span.get(to, (wf1, wf1))[0]

            # Check whether frm was still on the GT player at wf1 (eval pass-by ambiguity)
            by_id_wf1 = {tr['track_id']: tr for tr in by_wf.get(wf1, [])}
            gt_b1 = gt_boxes.get(sw['k'], {}).get(pid)
            frm_iou_wf1 = 0.0
            if gt_b1 is not None and frm in by_id_wf1:
                frm_iou_wf1 = float(iou_matrix([by_id_wf1[frm]['bbox']], [gt_b1])[0][0])
            to_interpolated = bool(by_id_wf1[to].get('interpolated', False)) if to in by_id_wf1 else False
            eval_ambig = bool(
                frm_iou_wf1 >= thr
                and t_frm != 'unknown'
                and t_to != 'unknown'
                and t_frm != t_to
            )

            if edge_hit:
                cat = 'frame_edge_exit_reentry'
            elif cross_cross:
                cat = 'cross_team_crossing'
            elif same_cross:
                cat = 'same_team_crossing'
            elif concurrent:
                cat = 'concurrent_handoff'
            else:
                cat = 'gap_fragmentation'

            counts[cat] += 1
            events.append(dict(
                player=pid,
                player_team=pinfo['team'],
                prev_k=sw['prev_k'],
                k=sw['k'],
                prev_wf=wf0,
                wf=wf1,
                gap_labels=sw['gap'],
                frm=frm,
                to=to,
                frm_team=t_frm,
                to_team=t_to,
                frm_end_wf=frm_end,
                to_start_wf=to_start,
                concurrent=concurrent,
                frm_iou_at_wf=round(frm_iou_wf1, 3),
                to_interpolated=to_interpolated,
                eval_ambig_opp_passby=eval_ambig,
                category=cat,
            ))

    # Count ping-pong swaps (A -> B -> A within <= 5 label frames on the same player)
    pingpong = 0
    for i in range(len(events) - 1):
        a, b = events[i], events[i + 1]
        if a['player'] == b['player'] and a['frm'] == b['to'] and a['to'] == b['frm'] and (b['k'] - a['k']) <= 5:
            pingpong += 2

    el = time.perf_counter() - t0
    return dict(
        name=ev['name'],
        total_swaps=len(events),
        team_flip_swaps=sum(1 for e in events if e['frm_team'] != e['to_team']),
        concurrent_swaps=sum(1 for e in events if e['concurrent']),
        pingpong_swaps=pingpong,
        eval_ambig_passby_swaps=sum(1 for e in events if e['eval_ambig_opp_passby']),
        interpolated_target_swaps=sum(1 for e in events if e['to_interpolated']),
        counts=dict(counts),
        runtime_ms=round(el * 1000.0, 2),
        events=events,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tracks', required=True)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--first', type=int, default=60)
    ap.add_argument('--step', type=int, default=6)
    ap.add_argument('--n_labels', type=int, default=150)
    ap.add_argument('--thr', type=float, default=0.5)
    ap.add_argument('--img_w', type=int, default=1920)
    ap.add_argument('--img_h', type=int, default=1080)
    ap.add_argument('--json', default=None)
    a = ap.parse_args()

    res = analyze_swaps(a.tracks, a.gt, a.first, a.step, a.n_labels, a.thr, a.img_w, a.img_h)
    print(
        f"{res['name']}: {res['total_swaps']} swaps "
        f"(team_flips={res['team_flip_swaps']}, concurrent={res['concurrent_swaps']}, "
        f"pingpong={res['pingpong_swaps']}, eval_ambig_passby={res['eval_ambig_passby_swaps']}, "
        f"to_interp={res['interpolated_target_swaps']}, {res['runtime_ms']:.1f} ms)"
    )
    for cat, cnt in sorted(res['counts'].items(), key=lambda x: -x[1]):
        pct = 100.0 * cnt / max(1, res['total_swaps'])
        print(f"  {cat:26s}: {cnt:3d} ({pct:5.1f}%)")
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
