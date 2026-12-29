#!/usr/bin/env python3
"""Offline tracklet split + stitch on top of BoT-SORT output (player tracking).

python src/stitch_tracks.py --inp tracks.json --team_json teams.json --out tracks_stitched.json \
    [--cluster_stitch] [--appearance --video clip.mp4 --reid osnet_weights.pt] [params]

Steps (video is decoded only for the optional sparse appearance term):
 1. Camera pan: per-frame global shift = median displacement of boxes that keep the same input track id
    between consecutive frames; cumulative pan gives pan-stabilised coordinates.
 2. Team-flip split: per input track, smooth the per-box team label (adaptive_kit.py output) with a rolling
    median over +-(smooth_win//2) observations; split the track wherever the smoothed team changes and both
    the run before and the run after last >= min_run observations (single-frame glitches never split).
 3. Optional overlap-freeze and scramble-cluster split (--cluster_stitch):
    - Mark frames where any two tracks overlap with IoU > --overlap_iou (default 0.30) and freeze appearance
      and velocity updates during those frames so overlapping players never corrupt each other's features.
    - Merge temporal overlap events into scramble clusters, cleanly split participating tracks at cluster exits
      without dropping boxes, and solve per-cluster N x N Hungarian assignment using clean pre/post trajectory
      alignment and boundary embeddings before global stitching.
 4. Tracklet team = majority vote of its per-box labels; only same-team tracklets may be stitched.
 5. Motion + optional boundary-only sparse appearance stitching: candidate link A->B if B starts after A ends,
    gap <= max_gap, and the pan-compensated, box-height-normalised distance between A's extrapolated end
    (damped velocity) and B's start (and the symmetric backward check) is within a gate that grows with the
    gap up to a cap. With --appearance, extracts sparse OSNet-x0.25 embeddings (--reid_mode part_hf uses
    turf-masked head/footwear-weighted part pooling; --reid_mode raw uses standard full-crop OSNet).
"""
import argparse
import collections
import json
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from common import iou_matrix
import safe_output


def non_grass_fraction(frame_bgr, bbox):
    """Return fraction of pixels in bbox that are NOT green turf (HSV 30..95, S>=40, V>=30)."""
    import cv2
    H, W = frame_bgr.shape[:2]
    x1 = max(0, int(round(bbox[0])))
    y1 = max(0, int(round(bbox[1])))
    x2 = min(W, int(round(bbox[2])))
    y2 = min(H, int(round(bbox[3])))
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 40, 30), (95, 255, 255))
    return float((green == 0).mean())


def suppress_duplicate_boxes(frame_tracks, track_lengths=None, iou_thresh=0.90):
    """Per-frame NMS-style duplicate-track suppression preferring real > high-conf > longer tracks."""
    if iou_thresh <= 0 or len(frame_tracks) < 2:
        return list(frame_tracks), 0
    track_lengths = track_lengths or {}
    order = sorted(
        range(len(frame_tracks)),
        key=lambda idx: (
            0 if frame_tracks[idx].get('interpolated') else 1,
            float(frame_tracks[idx].get('conf', 1.0)),
            int(track_lengths.get(frame_tracks[idx]['track_id'], 0)),
        ),
        reverse=True,
    )
    boxes = [t['bbox'] for t in frame_tracks]
    M = iou_matrix(boxes, boxes)
    kept_idx = []
    for idx in order:
        ti = frame_tracks[idx].get('team')
        if any(
            M[idx, k] >= iou_thresh and not (
                ti in ('A', 'B') and frame_tracks[k].get('team') in ('A', 'B') and ti != frame_tracks[k].get('team')
            )
            for k in kept_idx
        ):
            continue
        kept_idx.append(idx)
    kept_set = set(kept_idx)
    kept = [t for i, t in enumerate(frame_tracks) if i in kept_set]
    return kept, len(frame_tracks) - len(kept)


def extract_crop(frame, bbox):
    """Return an owned crop copy so callers do not retain full decoded frames."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, max(x1 + 2, x2)), min(H, max(y1 + 2, y2))
    return frame[y1:y2, x1:x2].copy()


def main():

    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', required=True, help='track file from track_players.py')
    ap.add_argument('--team_json', required=True, help='team labels from adaptive_kit.py, aligned with --inp')
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', default=None)
    ap.add_argument('--split', type=int, default=1)
    ap.add_argument('--smooth_win', type=int, default=7)
    ap.add_argument('--min_run', type=int, default=3)
    ap.add_argument('--max_gap', type=int, default=240, help='frames (30 fps)')
    ap.add_argument('--gate0', type=float, default=1.0, help='base gate, box heights')
    ap.add_argument('--gate_rate', type=float, default=0.04, help='gate growth per gap frame, box heights')
    ap.add_argument('--gate_max', type=float, default=3.0, help='gate cap, box heights')
    ap.add_argument('--vel_win', type=int, default=8)
    ap.add_argument('--vel_tau', type=float, default=10.0, help='velocity damping time constant, frames')
    ap.add_argument('--max_extrap', type=float, default=15.0, help='max frames of velocity extrapolation')
    ap.add_argument('--appearance', action='store_true')
    ap.add_argument('--video', default=None, help='source video, required with --appearance')
    ap.add_argument('--reid', default=None, help='ReID weights (OSNet-x0.25 .pt or .onnx), required with --appearance')
    ap.add_argument('--reid_mode', choices=['part_hf', 'raw'], default='part_hf',
                    help='part_hf: turf-masked head/footwear-weighted OSNet; raw: standard OSNet')
    ap.add_argument('--n_app', type=int, default=5, help='max clean boundary frames per tracklet side')
    ap.add_argument('--w_app', type=float, default=5.0, help='appearance cosine distance weight')
    ap.add_argument('--app_max', type=float, default=0.65, help='reject non-cluster link if cosine distance above this')
    ap.add_argument('--cluster_stitch', action='store_true',
                    help='enable overlap appearance freeze, scramble-cluster splitting, and N x N Hungarian assignment')
    ap.add_argument('--overlap_iou', type=float, default=0.30, help='IoU threshold for overlap freeze and clusters')
    ap.add_argument('--same_team_clusters', action='store_true',
                    help='restrict scramble clusters to same-team overlaps only (default: all overlaps)')
    ap.add_argument('--min_seg', type=int, default=3, help='minimum frames in a post-cluster split segment')
    ap.add_argument('--keep_bonus', type=float, default=0.25,
                    help='continuation prior favouring keeping an intact input track through a cluster')
    ap.add_argument('--w_vel', type=float, default=0.25, help='heading/velocity alignment weight in cluster stitching')
    ap.add_argument('--no_pan', action='store_true')
    ap.add_argument('--gap_split', type=int, default=0,
                    help='also split an input track wherever it has an internal gap of more than this many frames (0 = off)')
    ap.add_argument('--interp_max_gap', type=int, default=35,
                    help='linearly interpolate internal gaps up to this many frames on stitched tracks (0 disables)')
    ap.add_argument('--interp_max_iou', type=float, default=0.90,
                    help='skip an interpolated box if it overlaps a real detection on the same frame >= this IoU (0 disables)')
    ap.add_argument('--interp_min_nongrass', type=float, default=0.22,
                    help='when --video is provided, drop interpolated boxes with non-grass pixel fraction below this (0 disables)')
    ap.add_argument('--dedup_iou', type=float, default=0.90,
                    help='per-frame duplicate-track suppression IoU threshold (0 disables)')
    ap.add_argument('--drop_low_turf', type=float, default=0.15,
                    help='after stitching, drop output tracks whose median raw-turf box overlap is below this (0 disables; needs --video)')
    ap.add_argument('--drop_low_turf_min_len', type=int, default=5,
                    help='minimum real observations for the post-stitch low-turf track check')
    ap.add_argument('--drop_low_turf_conf', type=float, default=0.35,
                    help='after stitching, drop output tracks (>= 2 real boxes) whose median raw-turf overlap is below '
                         '--drop_low_turf_hi and whose median real-box confidence is below this (0 disables)')
    ap.add_argument('--drop_low_turf_hi', type=float, default=0.35,
                    help='median raw-turf overlap threshold used together with --drop_low_turf_conf')
    ap.add_argument('--drop_empty_grass', type=float, default=0.22,
                    help='after stitching, drop low-confidence output tracks (median real-box conf < 0.40) whose sampled '
                         'real boxes have median non-grass pixel fraction below this (0 disables; needs --video)')
    ap.add_argument('--homography', default=None, help='optional camera homography .npz (key G: per-frame 3x3 mapping frame t to frame 0); '
                   'replaces translation-only pan compensation with full homography compensation')
    ap.add_argument('--pitch_ref', default=None, help='optional 3x3 image-to-pitch homography (.npy or JSON) for the reference frame 0; '
                   'with --homography, gating is done in pitch metres and --gate0/--gate_rate/--gate_max are metres')
    ap.add_argument('--base_runtime', type=float, default=None)
    ap.add_argument('--profile_veto', action='store_true',
                    help='enable Layer-1 hair/shoe Lab profile mismatch veto and tie-breaker during stitching')
    ap.add_argument('--w_profile', type=float, default=0.05,
                    help='weight on soft profile mismatch penalty / compatible fragment boost')
    ap.add_argument('--hair_veto_l_diff', type=float, default=95.0,
                    help='head/hair luminance difference threshold for hard mismatch veto')
    ap.add_argument('--hair_veto_delta_e', type=float, default=110.0,
                    help='head/hair Lab Euclidean distance threshold for hard mismatch veto')
    ap.add_argument('--shoe_veto_delta_e', type=float, default=130.0,
                    help='shoe/cleat Lab Euclidean distance threshold for hard mismatch veto')
    ap.add_argument('--player_profiles', default=None,
                    help='optional player_profiles.json keyed by input track_id for jersey conflict veto')
    safe_output.add_cli_args(ap)
    a = ap.parse_args()
    safe_output.configure_cli(a, [getattr(a, 'out', None)])

    if a.pitch_ref and not a.homography:
        ap.error('--pitch_ref needs --homography')
    if a.appearance and not (a.video and a.reid):
        ap.error('--appearance needs --video and --reid')

    t_all = time.perf_counter()
    T = json.load(open(a.inp))
    TL = json.load(open(a.team_json))['teams']
    F = T['frames']
    n = len(F)

    # ---- attach team labels: the team json is aligned with the track file's per-frame track order
    for i, f in enumerate(F):
        for j, t in enumerate(f['tracks']):
            t['team_obs'] = TL[i][j]
    assert all(len(TL[i]) == len(f['tracks']) for i, f in enumerate(F)), 'team json not aligned with track file'


    def cen(b):
        return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])


    # ---- 1. camera pan
    pan = np.zeros((n, 2))
    for i in range(1, n):
        A = {t['track_id']: cen(t['bbox']) for t in F[i - 1]['tracks']}
        ds = [cen(t['bbox']) - A[t['track_id']] for t in F[i]['tracks'] if t['track_id'] in A]
        if len(ds) >= 3:
            pan[i] = np.median(ds, axis=0)
    if a.no_pan:
        pan[:] = 0
    cum = np.cumsum(pan, axis=0)

    # optional homography compensation: to_ref[t] maps frame-t pixels into the reference frame (or pitch metres)
    to_ref = None
    if a.homography:
        Gh = np.load(a.homography)['G'].astype(np.float64)
        if a.pitch_ref:
            if a.pitch_ref.endswith('.npy'):
                H_ref = np.load(a.pitch_ref)
            else:
                pj = json.load(open(a.pitch_ref))
                H_ref = np.array(pj['H_ref'] if isinstance(pj, dict) else pj, dtype=np.float64)
            Gh = np.einsum('ij,njk->nik', H_ref, Gh)
        to_ref = Gh

    def map_pt(t, p):
        if to_ref is None:
            return p - cum[t]
        q = to_ref[min(t, len(to_ref) - 1)] @ np.array([p[0], p[1], 1.0])
        return q[:2] / q[2]

    def map_h(t, b):
        # box height in the reference coordinate system (pixels, or metres in pitch mode)
        h = b[3] - b[1]
        if to_ref is None or not a.pitch_ref:
            return h
        cx = (b[0] + b[2]) / 2.0
        return float(np.linalg.norm(map_pt(t, np.array([cx, b[3]])) - map_pt(t, np.array([cx, b[1]]))))


    # ---- collect input tracks
    obs = collections.defaultdict(list)  # tid -> list of (frame, bbox, team)
    for i, f in enumerate(F):
        for t in f['tracks']:
            obs[t['track_id']].append((i, t['bbox'], t['team_obs']))
    raw_team = {tid: collections.Counter(x[2] for x in O).most_common(1)[0][0] for tid, O in obs.items()}

    # ---- optional overlap freeze & scramble-cluster detection
    overlap_any = collections.defaultdict(set)  # frame -> set of track_ids overlapping any other track
    clusters = []
    cut_after = collections.defaultdict(list)
    if a.cluster_stitch:
        clusters_by_frame = []
        for i, f in enumerate(F):
            trs = f['tracks']
            if len(trs) < 2:
                continue
            boxes = [t['bbox'] for t in trs]
            M = iou_matrix(boxes, boxes)
            adj = collections.defaultdict(set)
            for ai in range(len(trs)):
                for bi in range(ai + 1, len(trs)):
                    if M[ai, bi] > a.overlap_iou:
                        ta, tb = trs[ai]['track_id'], trs[bi]['track_id']
                        overlap_any[i].add(ta)
                        overlap_any[i].add(tb)
                        if (not a.same_team_clusters) or (raw_team[ta] == raw_team[tb]):
                            adj[ta].add(tb)
                            adj[tb].add(ta)
            seen = set()
            for u in adj:
                if u in seen:
                    continue
                comp = set()
                q = [u]
                seen.add(u)
                while q:
                    cur = q.pop()
                    comp.add(cur)
                    for nxt in adj[cur]:
                        if nxt not in seen:
                            seen.add(nxt)
                            q.append(nxt)
                if len(comp) >= 2:
                    clusters_by_frame.append((i, comp))

        for fi, comp in clusters_by_frame:
            merged = None
            for cl in reversed(clusters):
                if fi - cl['end'] <= 3 and (cl['tids'] & comp):
                    cl['end'] = max(cl['end'], fi)
                    cl['tids'] |= comp
                    merged = cl
                    break
            if merged is None:
                clusters.append(dict(start=fi, end=fi, tids=set(comp)))

        for cl in clusters:
            for tid in cl['tids']:
                cut_after[tid].append(cl['end'])

    # ---- 2. team-flip split (+ optional cluster-exit split)
    tracklets = []  # dict(obs=[...], src=tid)
    n_splits = 0
    for tid, O in obs.items():
        O.sort(key=lambda x: x[0])
        if a.gap_split:
            segs = [[O[0]]]
            for x0, x1 in zip(O, O[1:]):
                if x1[0] - x0[0] - 1 > a.gap_split:
                    segs.append([])
                segs[-1].append(x1)
            if len(segs) > 1:
                n_splits += len(segs) - 1
        else:
            segs = [O]

        team_segs = []
        for seg in segs:
            if not a.split or len(seg) < 2 * a.min_run:
                team_segs.append(seg)
                continue
            lab = np.array([0 if x[2] == seg[0][2] else 1 for x in seg])
            h = a.smooth_win // 2
            sm = np.array([int(np.median(lab[max(0, k - h):k + h + 1]) >= 0.5) for k in range(len(lab))])
            runs = []
            for k, v in enumerate(sm):
                if runs and runs[-1][0] == v:
                    runs[-1][2] = k
                else:
                    runs.append([v, k, k])
            cuts = []
            for r0, r1 in zip(runs, runs[1:]):
                if (r0[2] - r0[1] + 1) >= a.min_run and (r1[2] - r1[1] + 1) >= a.min_run:
                    cuts.append(r1[1])
            if not cuts:
                team_segs.append(seg)
                continue
            n_splits += len(cuts)
            bounds = [0] + cuts + [len(seg)]
            for s, e in zip(bounds, bounds[1:]):
                team_segs.append(seg[s:e])

        c_frames = sorted(set(cut_after.get(tid, []))) if a.cluster_stitch else []
        for seg in team_segs:
            if not c_frames:
                tracklets.append(dict(obs=seg, src=tid))
                continue
            cur = []
            ci = 0
            for x in seg:
                while ci < len(c_frames) and x[0] > c_frames[ci]:
                    if len(cur) >= a.min_seg:
                        tracklets.append(dict(obs=cur, src=tid))
                        n_splits += 1
                        cur = []
                    ci += 1
                cur.append(x)
            if cur:
                if len(cur) < a.min_seg and tracklets and tracklets[-1]['src'] == tid:
                    tracklets[-1]['obs'].extend(cur)
                else:
                    tracklets.append(dict(obs=cur, src=tid))

    for idx, tr in enumerate(tracklets):
        O = tr['obs']
        c = collections.Counter(x[2] for x in O)
        tr['team'] = c.most_common(1)[0][0]
        tr['start'] = O[0][0]
        tr['end'] = O[-1][0]
        tr['frames'] = set(x[0] for x in O)
        tr['id'] = idx

    # ---- 3. optional sparse boundary-only appearance & Layer-1 player profiles (with overlap freeze)
    app_time = 0.0
    n_crops = 0
    use_profiles = bool(a.profile_veto or a.player_profiles)
    if use_profiles:
        from player_profiles import (
            aggregate_visual_profile,
            extract_hair_shoe_features,
            profile_mismatch_penalty,
        )
    ext_profiles = {}
    if a.player_profiles:
        raw_pp = json.load(open(a.player_profiles))
        ext_profiles = raw_pp.get('tracks', raw_pp) if isinstance(raw_pp, dict) else {}

    need_crops = bool(a.appearance or (a.profile_veto and a.video))
    if need_crops:
        ta = time.perf_counter()
        import cv2
        embedder = None
        if a.appearance:
            from reid_embedder import FieldHockeyReID
            embedder = FieldHockeyReID(a.reid, mode=a.reid_mode)
        need = collections.defaultdict(list)  # frame -> list of (tracklet idx, side, bbox)
        for tr in tracklets:
            O = tr['obs']
            if a.cluster_stitch:
                clean = [x for x in O if tr['src'] not in overlap_any.get(x[0], ())]
                if not clean:
                    clean = O
                s_pool = clean[:min(len(clean), a.n_app * 3)]
                s_idx = np.unique(np.linspace(0, len(s_pool) - 1, min(a.n_app, len(s_pool))).round().astype(int))
                for k in s_idx:
                    need[s_pool[k][0]].append((tr['id'], 's', s_pool[k][1]))
                e_pool = clean[max(0, len(clean) - a.n_app * 3):]
                e_idx = np.unique(np.linspace(0, len(e_pool) - 1, min(a.n_app, len(e_pool))).round().astype(int))
                for k in e_idx:
                    need[e_pool[k][0]].append((tr['id'], 'e', e_pool[k][1]))
            else:
                pick = np.unique(np.linspace(0, len(O) - 1, min(a.n_app, len(O))).round().astype(int))
                for k in pick:
                    need[O[k][0]].append((tr['id'], 'b', O[k][1]))

        crops_list = []
        crop_meta = []
        vis_s = collections.defaultdict(list)
        vis_e = collections.defaultdict(list)
        max_need_f = max(need.keys()) if need else -1
        cap = cv2.VideoCapture(a.video)
        i = 0
        while i <= max_need_f:
            if i in need:
                ok, frame = cap.read()
                if not ok:
                    break
                for tid_, side, b in need[i]:
                    crop = extract_crop(frame, b)
                    if a.appearance:
                        crops_list.append(crop)
                        crop_meta.append((tid_, side))
                    if a.profile_veto:
                        feat = extract_hair_shoe_features(crop)
                        if side == 's':
                            vis_s[tid_].append(feat)
                        elif side == 'e':
                            vis_e[tid_].append(feat)
                        else:
                            vis_s[tid_].append(feat)
                            vis_e[tid_].append(feat)
            else:
                if not cap.grab():
                    break
            i += 1
        cap.release()
        if a.appearance:
            n_crops = len(crops_list)
            E_all = embedder.embed_crops(crops_list)
            embs_s = collections.defaultdict(list)
            embs_e = collections.defaultdict(list)
            for (tid_, side), e in zip(crop_meta, E_all):
                if side == 's':
                    embs_s[tid_].append(e)
                elif side == 'e':
                    embs_e[tid_].append(e)
                else:
                    embs_s[tid_].append(e)
                    embs_e[tid_].append(e)
            for tr in tracklets:
                es = np.mean(embs_s[tr['id']], axis=0)
                ee = np.mean(embs_e[tr['id']], axis=0)
                tr['emb_s'] = es / (np.linalg.norm(es) + 1e-9)
                tr['emb_e'] = ee / (np.linalg.norm(ee) + 1e-9)
        if a.profile_veto:
            for tr in tracklets:
                tr['prof_s'] = aggregate_visual_profile(vis_s[tr['id']])
                tr['prof_e'] = aggregate_visual_profile(vis_e[tr['id']])
        app_time = time.perf_counter() - ta

    if ext_profiles:
        for tr in tracklets:
            ep = ext_profiles.get(str(tr['src']))
            if ep:
                for key in ('prof_s', 'prof_e'):
                    if key not in tr:
                        tr[key] = dict(ep)
                    elif ep.get('jersey_number') is not None:
                        tr[key]['jersey_number'] = ep['jersey_number']


    # ---- 4. motion + cluster Hungarian + global stitching
    def end_state(tr, tail=True):
        O = tr['obs']
        if a.cluster_stitch:
            clean = [x for x in O if tr['src'] not in overlap_any.get(x[0], ())]
            src_O = clean if len(clean) >= 3 else O
        else:
            src_O = O
        W = src_O[-a.vel_win:] if tail else src_O[:a.vel_win]
        pts = np.array([map_pt(x[0], cen(x[1])) for x in W])
        hs = np.array([map_h(x[0], x[1]) for x in W])
        ts = np.array([x[0] for x in W], float)
        v = np.zeros(2)
        if len(W) >= 3 and ts[-1] > ts[0]:
            for d in range(2):
                v[d] = np.polyfit(ts, pts[:, d], 1)[0]
        k = -1 if tail else 0
        return pts[k], v, float(np.median(hs)), int(ts[k])


    def link_cost(A, B, in_cluster=False):
        gap = B['start'] - A['end']
        if gap <= 0 or gap > a.max_gap + 1 or A['team'] != B['team']:
            return None
        same_src = a.cluster_stitch and (A['src'] == B['src']) and (gap <= 2)
        pa, va, ha, ta_ = end_state(A, True)
        pb, vb, hb, tb_ = end_state(B, False)
        h = 0.5 * (ha + hb)
        dt = tb_ - ta_
        if dt <= 0:
            return 0.0 if same_src else None
        ex = min(dt, a.max_extrap)
        damp = np.exp(-max(0.0, dt - 1) / a.vel_tau)
        pred_a = pa + va * ex * damp
        pred_b = pb - vb * ex * damp
        d1 = np.linalg.norm(pred_a - pb) / h
        d2 = np.linalg.norm(pred_b - pa) / h
        d = 0.5 * (d1 + d2)
        gate = min(a.gate_max, a.gate0 + a.gate_rate * dt)
        if (not same_src) and d > gate:
            return None
        hr = max(ha, hb) / max(1e-6, min(ha, hb))
        if (not same_src) and hr > 1.6:
            return None
        cost = min(d / gate, 2.0) if a.cluster_stitch else (d / gate)
        if a.cluster_stitch and a.w_vel > 0:
            na, nb = np.linalg.norm(va), np.linalg.norm(vb)
            if na > 0.3 and nb > 0.3:
                vcos = float((va @ vb) / (na * nb))
                cost += a.w_vel * (1.0 - vcos) * 0.5
        if a.appearance:
            ad = 1.0 - float(A['emb_e'] @ B['emb_s'])
            if (not same_src) and (not in_cluster) and ad > a.app_max:
                return None
            cost += a.w_app * ad
        if use_profiles and ('prof_e' in A) and ('prof_s' in B):
            pen = profile_mismatch_penalty(
                A['prof_e'],
                B['prof_s'],
                check_veto=(not same_src) and (not in_cluster),
                veto_kwargs=dict(
                    hair_veto_l_diff=a.hair_veto_l_diff,
                    hair_veto_delta_e=a.hair_veto_delta_e,
                    shoe_veto_delta_e=a.shoe_veto_delta_e,
                ),
            )
            if pen is None:
                return None
            cost += a.w_profile * pen
        if same_src:
            cost -= a.keep_bonus
        return cost


    # union-find over chains
    parent = list(range(len(tracklets)))


    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x


    chain_frames = {tr['id']: set(tr['frames']) for tr in tracklets}
    succ = {}
    pred = {}
    n_links = 0
    n_cluster_links = 0

    if a.cluster_stitch:
        for cl in clusters:
            t_s, t_e = cl['start'], cl['end']
            ins = [tr for tr in tracklets
                   if tr['src'] in cl['tids'] and (t_s - 3) <= tr['end'] <= (t_e + 2) and tr['id'] not in succ]
            outs = [tr for tr in tracklets
                    if tr['src'] in cl['tids'] and (t_e - 2) <= tr['start'] <= (t_e + 8) and tr['id'] not in pred]
            for tm in set(tr['team'] for tr in ins):
                A_list = [tr for tr in ins if tr['team'] == tm]
                B_list = [tr for tr in outs if tr['team'] == tm]
                if not A_list or not B_list:
                    continue
                BIG = 1e6
                C = np.full((len(A_list), len(B_list)), BIG, dtype=np.float64)
                for i_a, A in enumerate(A_list):
                    for j_b, B in enumerate(B_list):
                        if A['id'] == B['id']:
                            continue
                        c = link_cost(A, B, in_cluster=True)
                        if c is not None:
                            C[i_a, j_b] = c
                ri, ci = linear_sum_assignment(C)
                for r, c_idx in zip(ri, ci):
                    if C[r, c_idx] < BIG * 0.5:
                        ia, ib = A_list[r]['id'], B_list[c_idx]['id']
                        ra, rb = find(ia), find(ib)
                        if ra != rb and not (chain_frames[ra] & chain_frames[rb]):
                            parent[rb] = ra
                            chain_frames[ra] |= chain_frames[rb]
                            succ[ia] = ib
                            pred[ib] = ia
                            n_cluster_links += 1
                            n_links += 1

    cands = []
    by_team = collections.defaultdict(list)
    for tr in tracklets:
        by_team[tr['team']].append(tr)
    for team_, L in by_team.items():
        L.sort(key=lambda t: t['end'])
        for A in L:
            if A['id'] in succ:
                continue
            for B in L:
                if B['id'] in pred:
                    continue
                c = link_cost(A, B, in_cluster=False)
                if c is not None:
                    cands.append((c, A['id'], B['id']))
    cands.sort()

    for c, ia, ib in cands:
        if ia in succ or ib in pred:
            continue
        ra, rb = find(ia), find(ib)
        if ra == rb:
            continue
        if chain_frames[ra] & chain_frames[rb]:
            continue
        parent[rb] = ra
        chain_frames[ra] |= chain_frames[rb]
        succ[ia] = ib
        pred[ib] = ia
        n_links += 1

    new_id = {}
    for tr in tracklets:
        r = find(tr['id'])
        if r not in new_id:
            new_id[r] = len(new_id) + 1
        tr['new'] = new_id[r]

    out_frames = [dict(win_frame=f['win_frame'], tracks=[]) for f in F]
    by_out_id = collections.defaultdict(list)
    for tr in tracklets:
        for i, b, tm in tr['obs']:
            src_t = [t for t in F[i]['tracks'] if t['bbox'] == b and t['track_id'] == tr['src']][0]
            row = dict(track_id=tr['new'], conf=src_t['conf'], bbox=b, team=tr['team'])
            if 'turf' in src_t:
                row['_turf'] = src_t['turf']
            out_frames[i]['tracks'].append(row)
            by_out_id[tr['new']].append((i, row))

    n_interpolated = 0
    if a.interp_max_gap > 0:
        for oid, items in by_out_id.items():
            items.sort(key=lambda x: x[0])
            for (i1, r1), (i2, r2) in zip(items, items[1:]):
                gap = i2 - i1 - 1
                if gap <= 0 or gap > a.interp_max_gap:
                    continue
                b1, b2 = r1['bbox'], r2['bbox']
                px1, py1 = float(cum[i1, 0]), float(cum[i1, 1])
                px2, py2 = float(cum[i2, 0]), float(cum[i2, 1])
                s1 = [b1[0] - px1, b1[1] - py1, b1[2] - px1, b1[3] - py1]
                s2 = [b2[0] - px2, b2[1] - py2, b2[2] - px2, b2[3] - py2]
                c_int = round(float(min(r1['conf'], r2['conf'])), 3)
                for k in range(i1 + 1, i2):
                    t = (k - i1) / (i2 - i1)
                    pxk, pyk = float(cum[k, 0]), float(cum[k, 1])
                    bk = [
                        round(s1[0] + t * (s2[0] - s1[0]) + pxk, 1),
                        round(s1[1] + t * (s2[1] - s1[1]) + pyk, 1),
                        round(s1[2] + t * (s2[2] - s1[2]) + pxk, 1),
                        round(s1[3] + t * (s2[3] - s1[3]) + pyk, 1),
                    ]
                    if a.interp_max_iou > 0:
                        real_boxes = [t['bbox'] for t in out_frames[k]['tracks']
                                      if not t.get('interpolated') and not (r1['team'] in ('A', 'B') and t.get('team') in ('A', 'B') and r1['team'] != t.get('team'))]
                        if real_boxes and float(iou_matrix([bk], real_boxes).max()) >= a.interp_max_iou:
                            continue
                        cross_real = [t['bbox'] for t in out_frames[k]['tracks']
                                      if not t.get('interpolated') and r1['team'] in ('A', 'B') and t.get('team') in ('A', 'B') and r1['team'] != t.get('team')]
                        if cross_real and float(iou_matrix([bk], cross_real).max()) >= 0.75:
                            continue
                    out_frames[k]['tracks'].append(dict(track_id=oid, conf=c_int, bbox=bk, team=r1['team'], interpolated=True))
                    n_interpolated += 1

    # Empty-grass candidates (low median real-box confidence) are sampled here so their frames can be
    # decoded inside the interpolated-ghost video pass below instead of a second pass over the video.
    eg_samples = collections.defaultdict(list)  # win_frame -> [(track_id, bbox)]
    if a.video and a.drop_empty_grass > 0:
        pre_by_id = collections.defaultdict(list)
        for fr in out_frames:
            for t in fr['tracks']:
                if not t.get('interpolated'):
                    pre_by_id[t['track_id']].append((fr['win_frame'], t))
        for tid, rs in pre_by_id.items():
            if float(np.median([t.get('conf', 1.0) for _, t in rs])) < 0.40:
                idx = np.unique(np.linspace(0, len(rs) - 1, min(9, len(rs))).round().astype(int))
                for k in idx:
                    eg_samples[rs[k][0]].append((tid, rs[k][1]['bbox']))
    eg_frames = {}  # win_frame -> decoded BGR frame

    n_ghost_dropped = 0
    if a.video and a.interp_min_nongrass > 0 and n_interpolated > 0:
        import cv2
        need_frames = {out_frames[i]['win_frame']: i for i in range(len(out_frames))
                       if any(t.get('interpolated') for t in out_frames[i]['tracks'])}
        if need_frames:
            cap = cv2.VideoCapture(a.video)
            max_wf = max(max(need_frames), max(eg_samples) if eg_samples else 0)
            fi = 0
            while fi <= max_wf:
                ok = cap.grab()
                if not ok:
                    break
                if fi in need_frames or fi in eg_samples:
                    ok2, frame_bgr = cap.retrieve()
                    if ok2 and fi in eg_samples:
                        eg_frames[fi] = frame_bgr
                    if ok2 and fi in need_frames:
                        idx_f = need_frames[fi]
                        kept_t = []
                        for t in out_frames[idx_f]['tracks']:
                            if t.get('interpolated') and non_grass_fraction(frame_bgr, t['bbox']) < (a.interp_min_nongrass if t.get('conf', 1.0) < 0.35 else 0.12):
                                n_ghost_dropped += 1
                                continue
                            kept_t.append(t)
                        out_frames[idx_f]['tracks'] = kept_t
                fi += 1
            cap.release()
            n_interpolated -= n_ghost_dropped

    n_lowturf_dropped = 0
    low_turf_output_ids = []
    turf_frac = collections.defaultdict(list)
    real_rows = []
    if a.video and a.drop_low_turf > 0:
        real_rows = [t for fr in out_frames for t in fr['tracks'] if not t.get('interpolated')]
        turf_frac = collections.defaultdict(list)
        if real_rows and all('_turf' in t for t in real_rows):
            # Reuse the per-box raw-turf overlap that pitch_mask.py already computed (identical mask).
            for t in real_rows:
                turf_frac[t['track_id']].append(float(t['_turf']))
        else:
            import cv2
            real_by_wf = {}
            for i, fr in enumerate(out_frames):
                rb = [t for t in fr['tracks'] if not t.get('interpolated')]
                if rb:
                    real_by_wf[fr['win_frame']] = rb
            if real_by_wf:
                cap = cv2.VideoCapture(a.video)
                max_wf = max(real_by_wf)
                fi = 0
                while fi <= max_wf:
                    ok = cap.grab()
                    if not ok:
                        break
                    if fi in real_by_wf:
                        ok2, frame_bgr = cap.retrieve()
                        if ok2:
                            hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
                            g = cv2.inRange(hsv, (30, 40, 30), (95, 255, 255))
                            g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
                            nc, lab, stt, _ = cv2.connectedComponentsWithStats(g)
                            if nc > 1:
                                kk = 1 + int(np.argmax(stt[1:, cv2.CC_STAT_AREA]))
                                m_raw = (lab == kk).astype(np.uint8)
                                ffm = m_raw.copy()
                                fmask = np.zeros((m_raw.shape[0] + 2, m_raw.shape[1] + 2), np.uint8)
                                cv2.floodFill(ffm, fmask, (0, 0), 1)
                                m_raw = m_raw | (1 - ffm)
                                Hm, Wm = m_raw.shape
                                for t in real_by_wf[fi]:
                                    x1, y1, x2, y2 = t['bbox']
                                    bx = m_raw[max(0, int(round(y1))):min(Hm, int(round(y2))),
                                               max(0, int(round(x1))):min(Wm, int(round(x2)))]
                                    turf_frac[t['track_id']].append(float(bx.mean()) if bx.size else 0.0)
                    fi += 1
                cap.release()
        low_turf_output_ids = sorted(tid for tid, v in turf_frac.items()
                                     if len(v) >= a.drop_low_turf_min_len and float(np.median(v)) < a.drop_low_turf)
        if low_turf_output_ids:
            drop = set(low_turf_output_ids)
            for fr in out_frames:
                keep = [t for t in fr['tracks'] if t['track_id'] not in drop]
                n_lowturf_dropped += len(fr['tracks']) - len(keep)
                fr['tracks'] = keep
    # Low-turf + low-confidence off-pitch equipment (reuses the turf overlaps gathered above, no extra decoding).
    low_turf_conf_output_ids = []
    if a.drop_low_turf_conf > 0 and turf_frac:
        conf_by_id = collections.defaultdict(list)
        for t in real_rows:
            conf_by_id[t['track_id']].append(float(t.get('conf', 1.0)))
        low_turf_conf_output_ids = sorted(
            tid for tid, v in turf_frac.items()
            if len(v) >= 2 and float(np.median(v)) < a.drop_low_turf_hi
            and float(np.median(conf_by_id[tid])) < a.drop_low_turf_conf)
        if low_turf_conf_output_ids:
            drop = set(low_turf_conf_output_ids)
            for fr in out_frames:
                fr['tracks'] = [t for t in fr['tracks'] if t['track_id'] not in drop]

    # Empty-grass tracks: only low-confidence candidates are checked, sampling up to 9 real boxes each,
    # with all sampled frames decoded in a single sequential grab pass.
    empty_grass_output_ids = []
    if a.video and a.drop_empty_grass > 0:
        real_by_id = collections.defaultdict(list)
        for i, fr in enumerate(out_frames):
            for t in fr['tracks']:
                if not t.get('interpolated'):
                    real_by_id[t['track_id']].append((fr['win_frame'], t))
        missing = set()
        ng = collections.defaultdict(list)
        cand = {tid: rs for tid, rs in real_by_id.items()
                if float(np.median([t.get('conf', 1.0) for _, t in rs])) < 0.40}
        samples = collections.defaultdict(list)  # win_frame -> [(tid, bbox)]
        for tid, rs in cand.items():
            idx = np.unique(np.linspace(0, len(rs) - 1, min(9, len(rs))).round().astype(int))
            for k in idx:
                samples[rs[k][0]].append((tid, rs[k][1]['bbox']))
        if samples:
            import cv2
            ng = collections.defaultdict(list)
            missing = {wf for wf in samples if wf not in eg_frames}
            for wf in samples:
                if wf in eg_frames:
                    for tid, bb in samples[wf]:
                        ng[tid].append(non_grass_fraction(eg_frames[wf], bb))
            if not missing:
                samples = {}
        if missing:
            cap = cv2.VideoCapture(a.video)
            max_wf = max(missing)
            fi = 0
            while fi <= max_wf:
                ok = cap.grab()
                if not ok:
                    break
                if fi in missing:
                    ok2, frame_bgr = cap.retrieve()
                    if ok2:
                        for tid, bb in samples[fi]:
                            ng[tid].append(non_grass_fraction(frame_bgr, bb))
                fi += 1
            cap.release()
        if ng:
            empty_grass_output_ids = sorted(tid for tid, v in ng.items()
                                            if v and float(np.median(v)) < a.drop_empty_grass)
            if empty_grass_output_ids:
                drop = set(empty_grass_output_ids)
                for fr in out_frames:
                    fr['tracks'] = [t for t in fr['tracks'] if t['track_id'] not in drop]

    for fr in out_frames:
        for t in fr['tracks']:
            t.pop('_turf', None)

    n_dedup_dropped = 0
    if a.dedup_iou > 0:
        trk_lens = collections.Counter()
        for fr in out_frames:
            for t in fr['tracks']:
                trk_lens[t['track_id']] += 1
        for fr in out_frames:
            kept_t, nd = suppress_duplicate_boxes(fr['tracks'], track_lengths=trk_lens, iou_thresh=a.dedup_iou)
            fr['tracks'] = kept_t
            n_dedup_dropped += nd

    el = time.perf_counter() - t_all
    base_rt = a.base_runtime if a.base_runtime is not None else T.get('runtime_s', 0)
    json.dump(dict(name=a.name or a.out, runtime_s=round(base_rt + el, 2), stitch_runtime_s=round(el, 2),
                   appearance_runtime_s=round(app_time, 2), base_runtime_s=base_rt, n_frames=n,
                   params={k: v for k, v in vars(a).items()},
                   n_input_ids=len(obs), n_tracklets=len(tracklets), n_splits=n_splits,
                   n_clusters=len(clusters), n_cluster_links=n_cluster_links, n_crops=n_crops,
                   n_links=n_links, n_output_ids=len(new_id), n_interpolated=n_interpolated,
                   n_ghost_dropped=n_ghost_dropped, n_dedup_dropped=n_dedup_dropped,
                   n_lowturf_dropped=n_lowturf_dropped, low_turf_output_ids=low_turf_output_ids,
                   low_turf_conf_output_ids=low_turf_conf_output_ids, empty_grass_output_ids=empty_grass_output_ids,
                   frames=out_frames), safe_output.cli_open(a.out, 'w'))
    print(f"{a.out}: input ids {len(obs)} -> tracklets {len(tracklets)} (splits {n_splits}, clusters {len(clusters)}) "
          f"-> output ids {len(new_id)} (links {n_links}, cluster_links {n_cluster_links}, interp {n_interpolated}, "
          f"ghost_drop {n_ghost_dropped}, dedup_drop {n_dedup_dropped}); "
          f"stitch {el:.2f}s (appearance {app_time:.2f}s, crops {n_crops})")

if __name__ == '__main__':
    main()
