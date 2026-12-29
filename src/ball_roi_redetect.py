#!/usr/bin/env python3
"""Trajectory-gated ROI ball re-detection for tree-shadow, camera-pan, and occlusion recovery.

Runs a fine-tuned ball YOLO detector (PyTorch .pt or OpenVINO model dir) on missed interior gap
frames of an already physics-filtered ball track, cropping a native 640x640 window centered on
the predicted ball position so the ball is never split across tile seams and remains at the
detector's native 1:1 training scale.

When --homography pitch_H.npz is provided, gap predictions are interpolated in pitch coordinates
and re-projected onto each frame so camera pans do not shift the crop or spatial gate off the
ball. Optional --extend_max_steps (> 0) also extends confirmed track ends forward and backward
along homography-stabilized velocity predictions to recover detections across longer gaps.

CLI usage:
  python src/ball_roi_redetect.py --inp ball_clean.json --video clip.mp4 --model ball_detector.pt \
      --out ball_roi.json [--homography pitch_H.npz] [--exclude_poly configs/scoreboard_polygon_example.json] \
      [--conf 0.15] [--gate 30.0] [--max_gap 25] [--extend_max_steps 30] [--interp_max_gap 6]
"""
import argparse
import json
import time
import cv2
import numpy as np
from ball_homography import load_homography
from ball_physics_filter import (
    _point_in_poly,
    interpolate_short_gaps,
    load_exclude_polygons,
    reject_bounce_spikes,
)
import safe_output


def build_gap_targets(track, max_gap=25, max_speed=45.0, homography=None, fps=29.97, max_pitch_speed=40.0):
    """Return {frame: (pred_x, pred_y)} for missed interior frames inside bounded gaps."""
    frames = sorted(track)
    det = [f for f in frames if track.get(f) is not None]
    targets = {}
    for a, b in zip(det, det[1:]):
        gap = b - a - 1
        if gap < 1 or gap > max_gap:
            continue
        pa, pb = track[a], track[b]
        use_pitch = False
        if homography is not None:
            spd_yd = homography.pitch_speed_yd_s(a, pa, b, pb, fps=fps)
            if spd_yd is not None:
                if spd_yd > max_pitch_speed:
                    continue
                use_pitch = True
        if not use_pitch:
            spd = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1])) / max(b - a, 1)
            if spd > max_speed:
                continue
        for f in range(a + 1, b):
            if use_pitch:
                pt = homography.interpolate_point(a, pa, b, pb, f)
                if pt is not None:
                    targets[f] = (float(pt[0]), float(pt[1]))
                    continue
            t = (f - a) / (b - a)
            targets[f] = (float(pa[0] + t * (pb[0] - pa[0])), float(pa[1] + t * (pb[1] - pa[1])))
    return targets


def _enhance_crop(crop, mode):
    if mode == 'none':
        return crop
    if mode == 'clahe':
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if mode == 'gamma':
        lut = np.array([min(255, int(((i / 255.0) ** (1.0 / 1.5)) * 255.0)) for i in range(256)], dtype=np.uint8)
        return cv2.LUT(crop, lut)
    raise ValueError(f'unknown enhance mode: {mode}')


def _estimate_velocity(track, anchor_f, direction, homography=None, fps=29.97, max_pitch_speed=35.0, max_px_speed=40.0):
    """Estimate ball velocity (in pitch yd/frame if homography valid, else px/frame) at anchor_f."""
    p0 = track[anchor_f]
    # Look back (opposite to extension direction) up to 6 frames for a clean velocity partner
    partner_f = None
    for df in range(1, 7):
        cand_f = anchor_f - direction * df
        if track.get(cand_f) is not None:
            partner_f = cand_f
            break
    if partner_f is None:
        return (0.0, 0.0, homography is not None and homography.is_valid(anchor_f))

    p1 = track[partner_f]
    df_signed = anchor_f - partner_f  # positive for forward (direction=+1), negative for backward (-1)
    if homography is not None:
        w0 = homography.img_to_pitch(anchor_f, p0[0], p0[1])
        w1 = homography.img_to_pitch(partner_f, p1[0], p1[1])
        if w0 is not None and w1 is not None:
            vx = (w0[0] - w1[0]) / df_signed
            vy = (w0[1] - w1[1]) / df_signed
            spd_yd_s = float(np.hypot(vx, vy)) * float(fps)
            if spd_yd_s > max_pitch_speed and spd_yd_s > 1e-6:
                scale = max_pitch_speed / spd_yd_s
                vx *= scale
                vy *= scale
            return (float(vx), float(vy), True)

    vx = (p0[0] - p1[0]) / df_signed
    vy = (p0[1] - p1[1]) / df_signed
    spd_px = float(np.hypot(vx, vy))
    if spd_px > max_px_speed and spd_px > 1e-6:
        scale = max_px_speed / spd_px
        vx *= scale
        vy *= scale
    return (float(vx), float(vy), False)


def _predict_next_pos(last_f, last_p, vx, vy, use_pitch, target_f, homography=None, damping=0.88):
    """Predict pixel (px, py) at target_f from (last_f, last_p) and velocity."""
    df = target_f - last_f
    damp = damping ** max(abs(df) - 1, 0)
    if use_pitch and homography is not None:
        w0 = homography.img_to_pitch(last_f, last_p[0], last_p[1])
        if w0 is not None:
            wx = w0[0] + vx * df * damp
            wy = w0[1] + vy * df * damp
            pt = homography.pitch_to_img(target_f, wx, wy)
            if pt is not None:
                return pt
    return (float(last_p[0] + vx * df * damp), float(last_p[1] + vy * df * damp))


def load_player_tracks(json_path):
    """Load per-frame player boxes from a stitched tracks JSON into {frame_idx: [(tid, box), ...]}."""
    data = json.load(open(json_path))
    per_frame = {}
    if isinstance(data, dict) and isinstance(data.get('frames'), list):
        for idx, row in enumerate(data['frames']):
            if isinstance(row, dict):
                fi = int(row.get('frame', row.get('f', idx)))
                dets = row.get('boxes') or row.get('tracks') or row.get('detections') or []
                tids = row.get('ids') or row.get('track_ids') or [None] * len(dets)
                out_f = []
                for tid, bx in zip(tids, dets):
                    if isinstance(bx, dict):
                        box = bx.get('box') or bx.get('bbox')
                        if box is not None and len(box) >= 4:
                            out_f.append((bx.get('track_id', bx.get('id')), [float(v) for v in box[:4]]))
                    elif bx is not None and len(bx) >= 4:
                        out_f.append((tid, [float(v) for v in bx[:4]]))
                if out_f:
                    per_frame[fi] = out_f
            elif isinstance(row, list):
                out_f = []
                for d in row:
                    if isinstance(d, dict):
                        box = d.get('box') or d.get('bbox')
                        if box is not None and len(box) >= 4:
                            out_f.append((d.get('track_id', d.get('id')), [float(v) for v in box[:4]]))
                if out_f:
                    per_frame[idx] = out_f
    elif isinstance(data, dict) and isinstance(data.get('tracks'), list):
        for row in data['tracks']:
            if 'boxes' in row and 'frames' in row:
                tid = row.get('track_id', row.get('id'))
                for fi, bx in zip(row['frames'], row['boxes']):
                    if bx is not None and len(bx) >= 4:
                        per_frame.setdefault(int(fi), []).append((tid, [float(v) for v in bx[:4]]))
    return per_frame


def _player_foot(box):
    return (0.5 * (float(box[0]) + float(box[2])), float(box[3]))


def find_nearest_player_foot(players, ball_pos, frame_idx, homography=None, max_yd=3.0, max_px=100.0):
    """Return (track_id, (fx, fy), dist) of the closest player foot within gate, or None."""
    if not players:
        return None
    best = None
    bx, by = float(ball_pos[0]), float(ball_pos[1])
    for tid, box in players:
        if tid is None:
            continue
        fx, fy = _player_foot(box)
        if homography is not None and max_yd is not None:
            d_yd = homography.pitch_distance_yd(frame_idx, (bx, by), frame_idx, (fx, fy))
            if d_yd is not None:
                if d_yd <= max_yd and (best is None or d_yd < best[2]):
                    best = (tid, (fx, fy), d_yd)
                continue
        d_px = float(np.hypot(fx - bx, fy - by))
        if d_px <= max_px and (best is None or d_px < best[2]):
            best = (tid, (fx, fy), d_px)
    return best


def _in_pitch_bounds(homography, frame_idx, cx, cy, pitch_bounds):
    if homography is None or frame_idx is None or pitch_bounds is None:
        return True
    wp = homography.img_to_pitch(frame_idx, cx, cy)
    if wp is None:
        return True
    xmin, xmax, ymin, ymax = pitch_bounds
    return (xmin <= wp[0] <= xmax) and (ymin <= wp[1] <= ymax)


def _detect_in_crop(model, img, px, py, W, H, crop_size, imgsz, conf, gate, enhance, polygons, device,
                    homography=None, frame_idx=None, gate_yd=None, pitch_bounds=None):
    """Crop 640x640 around (px, py), run model, return best (cx, cy, conf) within gate or None."""
    if not (-crop_size // 2 <= px <= W + crop_size // 2 and -crop_size // 2 <= py <= H + crop_size // 2):
        return None
    csz = min(crop_size, W, H)
    x0 = max(0, min(W - csz, int(round(px)) - csz // 2))
    y0 = max(0, min(H - csz, int(round(py)) - csz // 2))
    crop = _enhance_crop(img[y0:y0 + csz, x0:x0 + csz], enhance)
    res = model.predict(crop, imgsz=imgsz, conf=conf, verbose=False, device=device)[0]
    best = None
    if len(res.boxes):
        for xyxy, cf in zip(res.boxes.xyxy.numpy(), res.boxes.conf.numpy()):
            cx = x0 + 0.5 * (float(xyxy[0]) + float(xyxy[2]))
            cy = y0 + 0.5 * (float(xyxy[1]) + float(xyxy[3]))
            if polygons and any(_point_in_poly(cx, cy, poly) for poly in polygons):
                continue
            if not _in_pitch_bounds(homography, frame_idx, cx, cy, pitch_bounds):
                continue
            in_gate = False
            if homography is not None and frame_idx is not None and gate_yd is not None:
                d_yd = homography.pitch_distance_yd(frame_idx, (px, py), frame_idx, (cx, cy))
                if d_yd is not None:
                    in_gate = d_yd <= gate_yd
                else:
                    in_gate = float(np.hypot(cx - px, cy - py)) <= gate
            else:
                in_gate = float(np.hypot(cx - px, cy - py)) <= gate
            if in_gate and (best is None or float(cf) > best[2]):
                best = (cx, cy, float(cf))
    return best


def _step_speed_ok(f1, p1, f2, p2, homography, fps, max_pitch_speed, max_px_speed):
    if homography is not None:
        spd_yd = homography.pitch_speed_yd_s(f1, p1, f2, p2, fps=fps)
        if spd_yd is not None:
            return spd_yd <= max_pitch_speed
    df = max(abs(f2 - f1), 1)
    return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1])) / df <= max_px_speed


def redetect_gaps(track, video_path, model_path, crop_size=640, imgsz=640, conf=0.15, gate=30.0,
                  max_gap=25, max_speed=45.0, enhance='none', polygons=None, device='cpu', threads=8,
                  homography=None, fps=29.97, max_pitch_speed=40.0,
                  extend_max_steps=0, extend_conf=0.20, extend_gate=40.0,
                  extend_max_miss=6, extend_min_hits=2, extend_max_pitch_speed=45.0,
                  extend_max_speed=65.0, extend_backward=True,
                  gate_yd=None, extend_gate_yd=None, adaptive_miss_step=False,
                  player_tracks=None, stick_max_steps=0, stick_step=2,
                  stick_attach_yd=3.0, stick_attach_px=100.0,
                  stick_zone_yd=2.5, stick_zone_px=95.0,
                  stick_conf=0.22, stick_min_hits=2,
                  pitch_bounds=None, start_frame=0, end_frame=None):
    """Run targeted ROI ball detection on missed interior gap frames (and optional track-end extension)."""
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(threads)
    model = YOLO(model_path, task='detect')
    targets = build_gap_targets(
        track, max_gap=max_gap, max_speed=max_speed,
        homography=homography, fps=fps, max_pitch_speed=max_pitch_speed,
    )
    if not targets and extend_max_steps <= 0:
        return {}, dict(n_targets=0, n_inferences=0, n_hits=0, n_ext_fwd=0, n_ext_bwd=0, runtime_s=0.0)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f'cannot open video: {video_path}')
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    polygons = polygons or []

    # Identify segment ends for forward extension (gaps not already covered by interior targets)
    det_sorted = sorted(f for f, v in track.items() if v is not None)
    fwd_starts = {}  # anchor_f -> next_known_f (or total_frames)
    if extend_max_steps > 0 and det_sorted:
        for idx, a in enumerate(det_sorted):
            nxt = det_sorted[idx + 1] if idx + 1 < len(det_sorted) else total_frames
            if nxt - a - 1 > 0 and (a + 1) not in targets:
                fwd_starts[a] = nxt

    hits = {}
    ext_fwd_hits = {}
    stick_hits = {}
    t0 = time.perf_counter()
    fidx = int(start_frame)
    if fidx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
    n_inf = 0

    # Active forward extension state & optional stick-zone carrier recovery state
    fwd_state = None
    stick_state = None

    def flush_stick(bridged=False):
        nonlocal stick_state
        if stick_state is None:
            return
        pending = stick_state['pending']
        if len(pending) >= stick_min_hits or (bridged and len(pending) >= 1):
            for pf, pv in pending.items():
                stick_hits[pf] = pv
        stick_state = None

    def maybe_start_stick(last_f, last_p, stop_at):
        nonlocal stick_state
        if stick_max_steps <= 0 or not player_tracks:
            return
        if stop_at - last_f <= 2:
            return
        players = player_tracks.get(last_f) or player_tracks.get(last_f - 1)
        near = find_nearest_player_foot(
            players, last_p, last_f, homography=homography,
            max_yd=stick_attach_yd, max_px=stick_attach_px,
        )
        if near is not None:
            stick_state = dict(
                carrier_id=near[0],
                last_f=last_f,
                last_p=last_p,
                steps=0,
                stop_at=stop_at,
                pending={},
                hit_streak=0,
                hit_miss=0,
            )

    def flush_fwd(bridged=False, allow_stick=False):
        nonlocal fwd_state
        if fwd_state is None:
            return
        pending = fwd_state['pending']
        last_f = fwd_state['last_f']
        last_p = fwd_state['last_p']
        stop_at = fwd_state['stop_at']
        if len(pending) >= extend_min_hits or (bridged and len(pending) >= 1):
            for pf, pv in pending.items():
                ext_fwd_hits[pf] = pv
        else:
            last_f = fwd_state['anchor_f']
            last_p = fwd_state['anchor_p']
        fwd_state = None
        if allow_stick and not bridged:
            maybe_start_stick(last_f, last_p, stop_at)

    while True:
        if end_frame is not None and fidx >= int(end_frame):
            break
        ok, img = cap.read()
        if not ok:
            break

        # If we reached a known detection, close any active forward/stick recovery (checking bridge)
        if track.get(fidx) is not None:
            if stick_state is not None:
                bridged_s = (
                    (fidx - stick_state['last_f']) <= max(extend_max_miss, stick_step * 2)
                    and _step_speed_ok(
                        stick_state['last_f'], stick_state['last_p'], fidx, track[fidx],
                        homography, fps, extend_max_pitch_speed, extend_max_speed,
                    )
                )
                flush_stick(bridged=bridged_s)
            if fwd_state is not None:
                bridged = (
                    (fidx - fwd_state['last_f']) <= extend_max_miss
                    and _step_speed_ok(
                        fwd_state['last_f'], fwd_state['last_p'], fidx, track[fidx],
                        homography, fps, extend_max_pitch_speed, extend_max_speed,
                    )
                )
                flush_fwd(bridged=bridged, allow_stick=False)
            if fidx in fwd_starts:
                vx, vy, use_p = _estimate_velocity(track, fidx, +1, homography=homography, fps=fps)
                fwd_state = dict(
                    anchor_f=fidx, anchor_p=track[fidx], last_f=fidx, last_p=track[fidx],
                    vx=vx, vy=vy, use_pitch=use_p,
                    miss_streak=0, steps=0, pending={},
                    stop_at=fwd_starts[fidx],
                )
        elif fidx in targets:
            px, py = targets[fidx]
            best = _detect_in_crop(
                model, img, px, py, W, H, crop_size, imgsz, conf, gate, enhance, polygons, device,
                homography=homography, frame_idx=fidx, gate_yd=gate_yd, pitch_bounds=pitch_bounds,
            )
            n_inf += 1
            if best is not None:
                hits[fidx] = best
        elif fwd_state is not None:
            if fidx >= fwd_state['stop_at'] or fwd_state['steps'] >= extend_max_steps:
                flush_fwd(bridged=False, allow_stick=(fidx < fwd_state['stop_at']))
            else:
                fwd_state['steps'] += 1
                # Adaptive stepping: after 3 consecutive misses, check every 2nd frame to save CPU
                if adaptive_miss_step and fwd_state['miss_streak'] >= 3 and (fwd_state['steps'] % 2 == 1):
                    fwd_state['miss_streak'] += 1
                    if fwd_state['miss_streak'] >= extend_max_miss:
                        flush_fwd(bridged=False, allow_stick=True)
                    fidx += 1
                    continue
                px, py = _predict_next_pos(
                    fwd_state['last_f'], fwd_state['last_p'],
                    fwd_state['vx'], fwd_state['vy'], fwd_state['use_pitch'],
                    fidx, homography=homography,
                )
                eff_gate = min(extend_gate + 8.0 * fwd_state['miss_streak'], 80.0)
                eff_gate_yd = (
                    min(extend_gate_yd + 0.35 * fwd_state['miss_streak'], 4.5)
                    if extend_gate_yd is not None else None
                )
                best = _detect_in_crop(
                    model, img, px, py, W, H, crop_size, imgsz, extend_conf, eff_gate, enhance, polygons, device,
                    homography=homography, frame_idx=fidx, gate_yd=eff_gate_yd, pitch_bounds=pitch_bounds,
                )
                n_inf += 1
                if best is not None and _step_speed_ok(
                    fwd_state['last_f'], fwd_state['last_p'], fidx, best,
                    homography, fps, extend_max_pitch_speed, extend_max_speed,
                ):
                    prev_f, prev_p = fwd_state['last_f'], fwd_state['last_p']
                    df = fidx - prev_f
                    if homography is not None:
                        w0 = homography.img_to_pitch(prev_f, prev_p[0], prev_p[1])
                        w1 = homography.img_to_pitch(fidx, best[0], best[1])
                        if w0 is not None and w1 is not None:
                            fwd_state['vx'] = (w1[0] - w0[0]) / df
                            fwd_state['vy'] = (w1[1] - w0[1]) / df
                            fwd_state['use_pitch'] = True
                        else:
                            fwd_state['vx'] = (best[0] - prev_p[0]) / df
                            fwd_state['vy'] = (best[1] - prev_p[1]) / df
                            fwd_state['use_pitch'] = False
                    else:
                        fwd_state['vx'] = (best[0] - prev_p[0]) / df
                        fwd_state['vy'] = (best[1] - prev_p[1]) / df
                        fwd_state['use_pitch'] = False
                    fwd_state['last_f'] = fidx
                    fwd_state['last_p'] = best
                    fwd_state['miss_streak'] = 0
                    fwd_state['pending'][fidx] = best
                else:
                    fwd_state['miss_streak'] += 1
                    if fwd_state['miss_streak'] >= extend_max_miss:
                        flush_fwd(bridged=False, allow_stick=True)
        elif stick_state is not None:
            if fidx >= stick_state['stop_at'] or stick_state['steps'] >= stick_max_steps:
                flush_stick(bridged=False)
            else:
                stick_state['steps'] += 1
                # Check every stick_step frames while searching; switch to step=1 once a candidate hits
                should_check = (stick_state['hit_streak'] > 0) or (stick_state['steps'] % max(1, stick_step) == 0)
                if should_check:
                    players = player_tracks.get(fidx, []) if player_tracks else []
                    carrier_foot = None
                    for tid, box in players:
                        if tid == stick_state['carrier_id']:
                            carrier_foot = _player_foot(box)
                            break
                    if carrier_foot is None:
                        flush_stick(bridged=False)
                    else:
                        best = _detect_in_crop(
                            model, img, carrier_foot[0], carrier_foot[1], W, H,
                            crop_size, imgsz, stick_conf, stick_zone_px, enhance, polygons, device,
                            homography=homography, frame_idx=fidx, gate_yd=stick_zone_yd, pitch_bounds=pitch_bounds,
                        )
                        n_inf += 1
                        if best is not None and _step_speed_ok(
                            stick_state['last_f'], stick_state['last_p'], fidx, best,
                            homography, fps, extend_max_pitch_speed, extend_max_speed,
                        ):
                            prev_f, prev_p = stick_state['last_f'], stick_state['last_p']
                            stick_state['pending'][fidx] = best
                            stick_state['hit_streak'] += 1
                            stick_state['hit_miss'] = 0
                            stick_state['last_f'] = fidx
                            stick_state['last_p'] = best
                            if stick_state['hit_streak'] >= stick_min_hits:
                                # Re-acquired ball! Commit and resume step=1 forward trajectory tracking
                                stop_at = stick_state['stop_at']
                                df = max(fidx - prev_f, 1)
                                vx = vy = 0.0
                                use_p = False
                                if homography is not None:
                                    w0 = homography.img_to_pitch(prev_f, prev_p[0], prev_p[1])
                                    w1 = homography.img_to_pitch(fidx, best[0], best[1])
                                    if w0 is not None and w1 is not None:
                                        vx = (w1[0] - w0[0]) / df
                                        vy = (w1[1] - w0[1]) / df
                                        use_p = True
                                if not use_p:
                                    vx = (best[0] - prev_p[0]) / df
                                    vy = (best[1] - prev_p[1]) / df
                                flush_stick(bridged=False)
                                fwd_state = dict(
                                    anchor_f=fidx, anchor_p=best, last_f=fidx, last_p=best,
                                    vx=vx, vy=vy, use_pitch=use_p,
                                    miss_streak=0, steps=0, pending={},
                                    stop_at=stop_at,
                                )
                        else:
                            if stick_state['hit_streak'] > 0:
                                stick_state['hit_miss'] += 1
                                if stick_state['hit_miss'] > 1:
                                    stick_state['hit_streak'] = 0
                                    stick_state['hit_miss'] = 0
        fidx += 1

    flush_fwd(bridged=False, allow_stick=False)
    flush_stick(bridged=False)

    # Optional backward extension from segment starts across remaining long gaps
    ext_bwd_hits = {}
    if extend_max_steps > 0 and extend_backward:
        merged = dict(track)
        merged.update(hits)
        merged.update(ext_fwd_hits)
        merged.update(stick_hits)
        det_m = sorted(f for f, v in merged.items() if v is not None)
        bwd_jobs = []
        for idx, b in enumerate(det_m):
            if b < int(start_frame) or (end_frame is not None and b >= int(end_frame)):
                continue
            prev_f = det_m[idx - 1] if idx > 0 else max(-1, int(start_frame) - 1)
            gap = b - prev_f - 1
            if gap > max_gap or (prev_f == -1 and b > 0):
                start_f = max(prev_f + 1, b - extend_max_steps)
                if start_f < b:
                    bwd_jobs.append((start_f, b, prev_f))

        for start_f, anchor_b, prev_f in bwd_jobs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
            buf = {}
            for cf in range(start_f, anchor_b):
                ok, frame_img = cap.read()
                if not ok:
                    break
                buf[cf] = frame_img
            vx, vy, use_p = _estimate_velocity(merged, anchor_b, -1, homography=homography, fps=fps)
            last_f = anchor_b
            last_p = merged[anchor_b]
            miss_streak = 0
            pending = {}
            for cf in range(anchor_b - 1, start_f - 1, -1):
                if cf not in buf:
                    break
                px, py = _predict_next_pos(last_f, last_p, vx, vy, use_p, cf, homography=homography)
                eff_gate = min(extend_gate + 8.0 * miss_streak, 80.0)
                eff_gate_yd = min(extend_gate_yd + 0.35 * miss_streak, 4.5) if extend_gate_yd is not None else None
                best = _detect_in_crop(
                    model, buf[cf], px, py, W, H, crop_size, imgsz, extend_conf, eff_gate, enhance, polygons, device,
                    homography=homography, frame_idx=cf, gate_yd=eff_gate_yd, pitch_bounds=pitch_bounds,
                )
                n_inf += 1
                if best is not None and _step_speed_ok(
                    last_f, last_p, cf, best, homography, fps, extend_max_pitch_speed, extend_max_speed,
                ):
                    df = cf - last_f  # negative
                    if homography is not None:
                        w0 = homography.img_to_pitch(last_f, last_p[0], last_p[1])
                        w1 = homography.img_to_pitch(cf, best[0], best[1])
                        if w0 is not None and w1 is not None:
                            vx = (w1[0] - w0[0]) / df
                            vy = (w1[1] - w0[1]) / df
                            use_p = True
                        else:
                            vx = (best[0] - last_p[0]) / df
                            vy = (best[1] - last_p[1]) / df
                            use_p = False
                    else:
                        vx = (best[0] - last_p[0]) / df
                        vy = (best[1] - last_p[1]) / df
                        use_p = False
                    last_f = cf
                    last_p = best
                    miss_streak = 0
                    pending[cf] = best
                else:
                    miss_streak += 1
                    if miss_streak >= extend_max_miss:
                        break
            bridged = (
                prev_f >= 0
                and (last_f - prev_f) <= extend_max_miss
                and _step_speed_ok(last_f, last_p, prev_f, merged[prev_f], homography, fps, extend_max_pitch_speed, extend_max_speed)
            )
            if len(pending) >= extend_min_hits or (bridged and len(pending) >= 1):
                for pf, pv in pending.items():
                    ext_bwd_hits[pf] = pv
            buf.clear()

    cap.release()
    all_hits = dict(hits)
    all_hits.update(ext_fwd_hits)
    all_hits.update(stick_hits)
    all_hits.update(ext_bwd_hits)
    el = time.perf_counter() - t0
    return all_hits, dict(
        n_targets=len(targets),
        n_inferences=n_inf,
        n_hits=len(all_hits),
        n_interior_hits=len(hits),
        n_ext_fwd=len(ext_fwd_hits),
        n_stick_hits=len(stick_hits),
        n_ext_bwd=len(ext_bwd_hits),
        runtime_s=round(el, 2),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inp', required=True, help='physics-filtered ball JSON (before interpolation)')
    ap.add_argument('--video', required=True, help='source video file')
    ap.add_argument('--model', required=True, help='fine-tuned ball YOLO weights (.pt or OpenVINO dir)')
    ap.add_argument('--out', required=True, help='output ball JSON')
    ap.add_argument('--homography', default=None, help='optional pitch_H.npz for pitch-space prediction and interpolation')
    ap.add_argument('--fps', type=float, default=29.97, help='video frame rate for pitch-space speed')
    ap.add_argument('--exclude_poly', default=None, help='JSON file with static exclusion polygons')
    ap.add_argument('--crop_size', type=int, default=640)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--conf', type=float, default=0.15)
    ap.add_argument('--gate', type=float, default=30.0)
    ap.add_argument('--max_gap', type=int, default=25)
    ap.add_argument('--max_speed', type=float, default=45.0)
    ap.add_argument('--max_pitch_speed', type=float, default=40.0)
    ap.add_argument('--extend_max_steps', type=int, default=0, help='max frames to extend track ends forward/backward (0 disables)')
    ap.add_argument('--extend_conf', type=float, default=0.20, help='min confidence for track-end extension hits')
    ap.add_argument('--extend_gate', type=float, default=40.0, help='base spatial gate (px) for track-end extension')
    ap.add_argument('--extend_max_miss', type=int, default=6, help='stop extending after this many consecutive misses')
    ap.add_argument('--extend_min_hits', type=int, default=2, help='min consistent hits to keep an unbridged extension')
    ap.add_argument('--no_extend_backward', action='store_true', help='disable backward track-end extension')
    ap.add_argument('--gate_yd', type=float, default=None, help='pitch-space interior spatial gate (yd) when homography is valid')
    ap.add_argument('--extend_gate_yd', type=float, default=None, help='pitch-space extension spatial gate (yd) when homography is valid')
    ap.add_argument('--adaptive_miss_step', action='store_true', help='check every 2nd frame after 3 consecutive extension misses')
    ap.add_argument('--tracks', default=None, help='optional stitched player tracks JSON for stick-zone carrier ROI recovery')
    ap.add_argument('--stick_max_steps', type=int, default=0, help='max frames to search around carrier player foot/stick zone (0 disables)')
    ap.add_argument('--stick_step', type=int, default=2, help='frame stride while searching carrier stick zone')
    ap.add_argument('--stick_conf', type=float, default=0.22, help='min confidence for stick-zone ROI recovery')
    ap.add_argument('--stick_zone_yd', type=float, default=2.5, help='pitch-space gate (yd) around carrier foot for stick-zone recovery')
    ap.add_argument('--pitch_bounds', default=None, help='optional pitch bounds xmin,xmax,ymin,ymax in yards (e.g. -2,102,-2,62)')
    ap.add_argument('--enhance', choices=['none', 'clahe', 'gamma'], default='none')
    ap.add_argument('--interp_max_gap', type=int, default=6)
    ap.add_argument('--interp_max_pitch_speed', type=float, default=35.0)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=8)
    safe_output.add_cli_args(ap)
    a = ap.parse_args()
    safe_output.configure_cli(a, [getattr(a, 'out', None)])

    data = json.load(open(a.inp))
    raw_frames = data['frames']
    track = {}
    for d in raw_frames:
        f = int(d['frame'])
        b = d.get('ball')
        track[f] = (float(b[0]), float(b[1]), float(d.get('conf', 1.0))) if (b and not d.get('interpolated')) else None

    polygons = load_exclude_polygons(a.exclude_poly) if a.exclude_poly else None
    homography = load_homography(a.homography) if a.homography else None
    player_tracks = load_player_tracks(a.tracks) if a.tracks else None
    pitch_bounds = tuple(float(v) for v in a.pitch_bounds.split(',')) if a.pitch_bounds else None
    hits, roi_stats = redetect_gaps(
        track, a.video, a.model, crop_size=a.crop_size, imgsz=a.imgsz, conf=a.conf,
        gate=a.gate, max_gap=a.max_gap, max_speed=a.max_speed, enhance=a.enhance,
        polygons=polygons, device=a.device, threads=a.threads,
        homography=homography, fps=a.fps, max_pitch_speed=a.max_pitch_speed,
        extend_max_steps=a.extend_max_steps, extend_conf=a.extend_conf,
        extend_gate=a.extend_gate, extend_max_miss=a.extend_max_miss,
        extend_min_hits=a.extend_min_hits, extend_backward=not a.no_extend_backward,
        gate_yd=a.gate_yd, extend_gate_yd=a.extend_gate_yd,
        adaptive_miss_step=a.adaptive_miss_step,
        player_tracks=player_tracks, stick_max_steps=a.stick_max_steps,
        stick_step=a.stick_step, stick_conf=a.stick_conf,
        stick_zone_yd=a.stick_zone_yd,
        pitch_bounds=pitch_bounds,
    )
    aug = dict(track)
    for f, v in hits.items():
        aug[f] = v
    aug, rem_spike = reject_bounce_spikes(aug, homography=homography, fps=a.fps)
    fin, filled = interpolate_short_gaps(
        aug, max_gap=a.interp_max_gap, frames=sorted(track),
        homography=homography, fps=a.fps, max_pitch_speed=a.interp_max_pitch_speed,
    )
    filled_set = set(filled)
    roi_set = set(hits)

    out_frames = []
    for d in raw_frames:
        f = int(d['frame'])
        v = fin.get(f)
        if v is None:
            out_frames.append(dict(frame=f, ball=None, conf=0.0))
        else:
            row = dict(frame=f, ball=[round(v[0], 1), round(v[1], 1)], conf=round(v[2], 3))
            if f in filled_set:
                row['interpolated'] = True
            elif f in roi_set:
                row['roi_recovered'] = True
            out_frames.append(row)

    out_obj = dict(data)
    out_obj['frames'] = out_frames
    out_obj['roi_redetect'] = {
        **roi_stats,
        'n_removed_spike': len(rem_spike),
        'n_interpolated': len(filled),
        'homography_used': homography is not None,
    }
    json.dump(out_obj, safe_output.cli_open(a.out, 'w'))
    print(f"{a.out}: targets={roi_stats['n_targets']} hits={roi_stats['n_hits']} "
          f"(int={roi_stats['n_interior_hits']} fwd={roi_stats['n_ext_fwd']} bwd={roi_stats['n_ext_bwd']}) "
          f"interp={len(filled)} ({roi_stats['runtime_s']:.2f}s)")


if __name__ == '__main__':
    main()
