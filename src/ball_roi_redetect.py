#!/usr/bin/env python3
"""Trajectory-gated ROI ball re-detection for tree-shadow and short-occlusion recovery.

Runs a fine-tuned ball YOLO detector only on missed interior gap frames of an already physics-filtered
ball track, cropping a native 640x640 window centered on the linearly predicted ball position so the
ball is never split across tile seams and remains at the detector's native 1:1 training scale.

CLI usage:
  python src/ball_roi_redetect.py --inp ball_clean.json --video clip.mp4 --model ball_detector.pt       --out ball_roi.json [--exclude_poly configs/scoreboard_polygon_example.json]       [--conf 0.15] [--gate 30.0] [--max_gap 25] [--interp_max_gap 6]
"""
import argparse
import json
import time
import cv2
import numpy as np
from ball_physics_filter import (
    _point_in_poly,
    interpolate_short_gaps,
    load_exclude_polygons,
    reject_bounce_spikes,
)


def build_gap_targets(track, max_gap=25, max_speed=45.0):
    """Return {frame: (pred_x, pred_y)} for missed interior frames inside bounded gaps."""
    frames = sorted(track)
    det = [f for f in frames if track.get(f) is not None]
    targets = {}
    for a, b in zip(det, det[1:]):
        gap = b - a - 1
        if gap < 1 or gap > max_gap:
            continue
        pa, pb = track[a], track[b]
        spd = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1])) / max(b - a, 1)
        if spd > max_speed:
            continue
        for f in range(a + 1, b):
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


def redetect_gaps(track, video_path, model_path, crop_size=640, imgsz=640, conf=0.15, gate=30.0,
                  max_gap=25, max_speed=45.0, enhance='none', polygons=None, device='cpu', threads=8):
    """Run targeted ROI ball detection on missed interior gap frames and return {frame: (x, y, conf)}."""
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(threads)
    model = YOLO(model_path)
    targets = build_gap_targets(track, max_gap=max_gap, max_speed=max_speed)
    if not targets:
        return {}, dict(n_targets=0, n_hits=0, runtime_s=0.0)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f'cannot open video: {video_path}')
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    polygons = polygons or []

    hits = {}
    t0 = time.perf_counter()
    fidx = 0
    n_inf = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if fidx in targets:
            px, py = targets[fidx]
            csz = min(crop_size, W, H)
            x0 = max(0, min(W - csz, int(round(px)) - csz // 2))
            y0 = max(0, min(H - csz, int(round(py)) - csz // 2))
            crop = _enhance_crop(img[y0:y0 + csz, x0:x0 + csz], enhance)
            res = model.predict(crop, imgsz=imgsz, conf=conf, verbose=False, device=device)[0]
            n_inf += 1
            best = None
            if len(res.boxes):
                for xyxy, cf in zip(res.boxes.xyxy.numpy(), res.boxes.conf.numpy()):
                    cx = x0 + 0.5 * (float(xyxy[0]) + float(xyxy[2]))
                    cy = y0 + 0.5 * (float(xyxy[1]) + float(xyxy[3]))
                    if polygons and any(_point_in_poly(cx, cy, poly) for poly in polygons):
                        continue
                    d = float(np.hypot(cx - px, cy - py))
                    if d <= gate and (best is None or float(cf) > best[2]):
                        best = (cx, cy, float(cf))
            if best is not None:
                hits[fidx] = best
        fidx += 1
    cap.release()
    el = time.perf_counter() - t0
    return hits, dict(n_targets=len(targets), n_inferences=n_inf, n_hits=len(hits), runtime_s=round(el, 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inp', required=True, help='physics-filtered ball JSON (before interpolation)')
    ap.add_argument('--video', required=True, help='source video file')
    ap.add_argument('--model', required=True, help='fine-tuned ball YOLO weights (.pt)')
    ap.add_argument('--out', required=True, help='output ball JSON')
    ap.add_argument('--exclude_poly', default=None, help='JSON file with static exclusion polygons')
    ap.add_argument('--crop_size', type=int, default=640)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--conf', type=float, default=0.15)
    ap.add_argument('--gate', type=float, default=30.0)
    ap.add_argument('--max_gap', type=int, default=25)
    ap.add_argument('--max_speed', type=float, default=45.0)
    ap.add_argument('--enhance', choices=['none', 'clahe', 'gamma'], default='none')
    ap.add_argument('--interp_max_gap', type=int, default=6)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()

    data = json.load(open(a.inp))
    raw_frames = data['frames']
    track = {}
    for d in raw_frames:
        f = int(d['frame'])
        b = d.get('ball')
        track[f] = (float(b[0]), float(b[1]), float(d.get('conf', 1.0))) if (b and not d.get('interpolated')) else None

    polygons = load_exclude_polygons(a.exclude_poly) if a.exclude_poly else None
    hits, roi_stats = redetect_gaps(
        track, a.video, a.model, crop_size=a.crop_size, imgsz=a.imgsz, conf=a.conf,
        gate=a.gate, max_gap=a.max_gap, max_speed=a.max_speed, enhance=a.enhance,
        polygons=polygons, device=a.device, threads=a.threads,
    )
    aug = dict(track)
    for f, v in hits.items():
        aug[f] = v
    aug, rem_spike = reject_bounce_spikes(aug)
    fin, filled = interpolate_short_gaps(aug, max_gap=a.interp_max_gap, frames=sorted(track))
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
    out_obj['roi_redetect'] = {**roi_stats, 'n_removed_spike': len(rem_spike), 'n_interpolated': len(filled)}
    json.dump(out_obj, open(a.out, 'w'))
    print(f"{a.out}: targets={roi_stats['n_targets']} hits={roi_stats['n_hits']} "
          f"interp={len(filled)} ({roi_stats['runtime_s']:.2f}s)")


if __name__ == '__main__':
    main()
