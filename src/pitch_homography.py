#!/usr/bin/env python3
"""Pitch homography: camera motion between frames and optional 2D pitch coordinates.

Architecture
  1. Per-frame camera homographies. Shi-Tomasi corners are detected on the green turf with player
     boxes masked out, tracked to the next frame with pyramidal Lucas-Kanade flow and checked
     forward-backward, and a RANSAC homography is fitted. Frames are processed at half resolution
     and the homography is scaled back to full-resolution pixels.
  2. Overlapping keyframe chain. Keyframes are taken every K frames (default 15). Each keyframe is
     registered directly to the next keyframe with the same masked LK + RANSAC procedure, and the
     keyframe-to-keyframe homographies are multiplied (never averaged) to give each keyframe its
     mapping to frame 0. A frame between two keyframes is tied to the preceding keyframe through the
     short consecutive-frame chain. Direct registration over 15 frames avoids the slow drift of
     chaining about 1000 consecutive frame pairs.
     If a keyframe pair fails the quality checks (too few inliers or an implausible transform), the
     consecutive-frame chain between those two keyframes is used for that link instead.
  3. Optional venue calibration. A small JSON file lists known field-plane correspondences
     (u, v) <-> (X_m, Y_m) on one reference frame, for example yard line x hash line intersections
     picked by hand. H_ref maps the reference frame to pitch metres and is propagated to every frame
     through the camera chain (see image_to_pitch).

Output motion file (.npz): G (N, 3, 3), where G[t] maps pixel coordinates of frame t to frame 0
(G[0] = I); kfs; failed_keyframe_pairs; runtime_sec.

Usage
  python src/pitch_homography.py motion --video clip.mp4 --tracks tracks.json --out motion.npz
  python src/pitch_homography.py calibrate --points calib_clip1.json --out calib_clip1_H.json
  python src/pitch_homography.py project --motion motion.npz --calib calib_clip1_H.json \
      --tracks tracks_stitched.json --out tracks_pitch.json
  python src/pitch_homography.py drift --video clip.mp4 --motion motion.npz --tracks tracks.json --lags 30,60
"""
import argparse
import json
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------- masking

def get_turf_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Binary mask of the green turf (HSV hue 30-95, saturation >= 40, value >= 30), closed and filled."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (30, 40, 30), (95, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.full(mask.shape, 255, np.uint8)
    field = np.zeros_like(mask)
    field[labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])] = 255
    contours, _ = cv2.findContours(field, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(field, contours, -1, 255, thickness=cv2.FILLED)
    return cv2.erode(field, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))


def mask_players(mask: np.ndarray, boxes: List[List[float]], scale: float = 1.0, dilate: int = 8) -> np.ndarray:
    """Remove player boxes (scaled to the mask resolution, dilated) from a feature mask."""
    if not boxes:
        return mask
    out = mask.copy()
    h, w = out.shape[:2]
    for x1, y1, x2, y2 in boxes:
        xa, ya = max(0, int(round(x1 * scale)) - dilate), max(0, int(round(y1 * scale)) - dilate)
        xb, yb = min(w, int(round(x2 * scale)) + dilate), min(h, int(round(y2 * scale)) + dilate)
        if xb > xa and yb > ya:
            out[ya:yb, xa:xb] = 0
    return out


# ---------------------------------------------------------------- pairwise homography

def is_plausible(H: Optional[np.ndarray], shape: Tuple[int, int]) -> bool:
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    if not 0.05 < np.linalg.det(H) < 20.0:
        return False
    if abs(H[2, 0]) > 2e-3 or abs(H[2, 1]) > 2e-3:
        return False
    h, w = shape
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float).T
    q = H @ corners
    if np.any(np.abs(q[2]) < 1e-6):
        return False
    poly = (q[:2] / q[2]).T.astype(np.float32)
    if not cv2.isContourConvex(poly):
        return False
    area = cv2.contourArea(poly)
    return 0.2 * w * h <= area <= 3.0 * w * h


def pair_homography(gray_a: np.ndarray, gray_b: np.ndarray, mask_a: np.ndarray,
                    ransac_thresh: float = 1.5, min_inliers: int = 25) -> Tuple[np.ndarray, int, bool]:
    """Homography mapping gray_a pixels to gray_b pixels. Returns (H, inliers, ok)."""
    pts_a = cv2.goodFeaturesToTrack(gray_a, maxCorners=800, qualityLevel=0.01, minDistance=7, mask=mask_a)
    if pts_a is None or len(pts_a) < min_inliers:
        return np.eye(3), 0, False
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    pts_b, st_f, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, pts_a, None, **lk)
    pts_back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, pts_b, None, **lk)
    fb = np.linalg.norm((pts_a - pts_back).reshape(-1, 2), axis=1)
    ok = (st_f.ravel() == 1) & (st_b.ravel() == 1) & (fb < 1.0)
    p0, p1 = pts_a[ok].reshape(-1, 2), pts_b[ok].reshape(-1, 2)
    if len(p0) >= min_inliers:
        H, inl = cv2.findHomography(p0, p1, cv2.RANSAC, ransac_thresh)
        n_inl = int(inl.sum()) if inl is not None else 0
        if n_inl >= min_inliers and is_plausible(H, gray_a.shape):
            return H.astype(np.float64), n_inl, True
    else:
        n_inl = len(p0)
    # fallback: median translation
    T = np.eye(3)
    if len(p0):
        T[:2, 2] = np.median(p1 - p0, axis=0)
    return T, n_inl, False


def load_boxes(tracks_path: Optional[str]) -> Dict[int, List[List[float]]]:
    boxes: Dict[int, List[List[float]]] = {}
    if tracks_path:
        for fr in json.load(open(tracks_path)).get("frames", []):
            boxes[fr["win_frame"]] = [t["bbox"] for t in fr.get("tracks", []) if "bbox" in t]
    return boxes


def estimate_motion(video: str, tracks: Optional[str] = None, keyframe_interval: int = 15) -> Dict[str, np.ndarray]:
    """Camera homographies G[t] (frame t -> frame 0) from consecutive pairs and a keyframe chain."""
    t_start = time.time()
    boxes = load_boxes(tracks)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise IOError(f"cannot open video: {video}")
    S, Si = np.diag([0.5, 0.5, 1.0]), np.diag([2.0, 2.0, 1.0])
    halves = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h = cv2.resize(f, (f.shape[1] // 2, f.shape[0] // 2))
        halves.append((cv2.cvtColor(h, cv2.COLOR_BGR2GRAY), get_turf_mask(h)))
    cap.release()
    n = len(halves)

    def pair(a: int, b: int):
        ga, ma = halves[a]
        gb, _ = halves[b]
        H, inl, ok = pair_homography(ga, gb, mask_players(ma, boxes.get(a, []), 0.5))
        return Si @ H @ S, inl, ok

    # consecutive-frame chain C[t]: frame t -> frame 0
    C = [np.eye(3)]
    consec_failed = 0
    for t in range(1, n):
        H, _, ok = pair(t - 1, t)
        consec_failed += not ok
        C.append(C[-1] @ np.linalg.inv(H))
    C = np.array(C)

    kfs = list(range(0, n, keyframe_interval))
    if kfs[-1] != n - 1:
        kfs.append(n - 1)
    Gk = [np.eye(3)]
    failed_kf = []
    for j in range(len(kfs) - 1):
        a, b = kfs[j], kfs[j + 1]
        H, _, ok = pair(a, b)
        if not ok:  # fall back to the consecutive chain across this keyframe interval
            H = np.linalg.inv(C[b]) @ C[a]
            failed_kf.append(a)
        Gk.append(Gk[-1] @ np.linalg.inv(H))
    Gk = np.array(Gk)

    kidx = np.searchsorted(np.array(kfs), np.arange(n), side="right") - 1
    G = np.array([Gk[k] @ np.linalg.inv(C[kfs[k]]) @ C[t] for t, k in enumerate(kidx)])
    G /= G[:, 2:, 2:]
    return dict(G=G, C=C, kfs=np.array(kfs), failed_keyframe_pairs=np.array(failed_kf, int),
                consecutive_failures=consec_failed, runtime_sec=time.time() - t_start, total_frames=n)


# ---------------------------------------------------------------- calibration and projection

def calibrate_reference(points: List[dict]) -> Tuple[np.ndarray, float]:
    """points: [{"image": [u, v], "pitch": [X_m, Y_m]}, ...], at least 4, on one reference frame.
    Returns H_ref (reference-frame pixels -> pitch metres) and the RMS reprojection error in metres."""
    if len(points) < 4:
        raise ValueError("at least 4 correspondences are required")
    src = np.array([p["image"] for p in points], np.float64)
    dst = np.array([p["pitch"] for p in points], np.float64)
    if len(points) == 4:
        H = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32)).astype(np.float64)
    else:
        H, _ = cv2.findHomography(src, dst, 0)
    err = np.linalg.norm(project_points(src, H) - dst, axis=1)
    return H, float(np.sqrt(np.mean(err ** 2)))


def project_points(pts: np.ndarray, H: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, np.float64)).reshape(-1, 2)


def image_to_pitch(G: np.ndarray, H_ref: np.ndarray, ref_frame: int = 0) -> np.ndarray:
    """Per-frame 3x3 mappings from frame-t pixels to pitch metres.
    G[t] maps frame t to frame 0, so a point in frame t goes to frame 0 through G[t], from frame 0
    to the reference frame r through inv(G[r]), and then to metres through H_ref."""
    return np.array([H_ref @ np.linalg.inv(G[ref_frame]) @ G[t] for t in range(len(G))])


# ---------------------------------------------------------------- drift check

def window_drift(video: str, G: np.ndarray, tracks: Optional[str], lag: int, stride: int = 30) -> dict:
    """Median reprojection error over windows of lag frames. Static background corners detected at the
    window start are tracked with forward-backward checked LK to the window end and compared with the
    prediction inv(G[s+lag]) @ G[s]."""
    boxes = load_boxes(tracks)
    cap = cv2.VideoCapture(video)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release()

    def feat_mask(i):
        m = np.full(frames[i].shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes.get(i, []):
            m[max(0, int(y1) - 10):int(y2) + 10, max(0, int(x1) - 10):int(x2) + 10] = 0
        return m

    errs = []
    for s in range(0, len(frames) - lag, stride):
        p = cv2.goodFeaturesToTrack(frames[s], 800, 0.005, 12, mask=feat_mask(s))
        if p is None:
            continue
        p = p.reshape(-1, 2)
        alive = np.ones(len(p), bool)
        cur = p.copy()
        for i in range(s, s + lag):
            idx = np.where(alive)[0]
            if not len(idx):
                break
            src = cur[idx].reshape(-1, 1, 2).astype(np.float32)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(frames[i], frames[i + 1], src, None, winSize=(31, 31), maxLevel=4)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(frames[i + 1], frames[i], p1, None, winSize=(31, 31), maxLevel=4)
            fb = np.linalg.norm((pb - src).reshape(-1, 2), axis=1)
            good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.7)
            q = p1.reshape(-1, 2)
            h, w = frames[i].shape
            good &= (q[:, 0] > 2) & (q[:, 0] < w - 3) & (q[:, 1] > 2) & (q[:, 1] < h - 3)
            for x1, y1, x2, y2 in boxes.get(i + 1, []):
                good &= ~((q[:, 0] > x1 - 10) & (q[:, 0] < x2 + 10) & (q[:, 1] > y1 - 10) & (q[:, 1] < y2 + 10))
            cur[idx[good]] = q[good]
            alive[idx[~good]] = False
        ii = np.where(alive)[0]
        if len(ii) < 10:
            continue
        pred = project_points(p[ii], np.linalg.inv(G[s + lag]) @ G[s])
        errs.append(float(np.median(np.linalg.norm(pred - cur[ii], axis=1))))
    return dict(lag=lag, windows=len(errs), median_px=round(float(np.median(errs)), 2) if errs else None,
                p90_px=round(float(np.percentile(errs, 90)), 2) if errs else None)


# ---------------------------------------------------------------- CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("motion")
    m.add_argument("--video", required=True)
    m.add_argument("--tracks", default=None, help="track file whose boxes are masked out of feature detection")
    m.add_argument("--keyframe_interval", type=int, default=15)
    m.add_argument("--out", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--points", required=True,
                   help='JSON {"ref_frame": 0, "points": [{"image": [u, v], "pitch": [X, Y]}, ...]}')
    c.add_argument("--out", required=True)
    p = sub.add_parser("project")
    p.add_argument("--motion", required=True)
    p.add_argument("--calib", required=True)
    p.add_argument("--tracks", required=True)
    p.add_argument("--out", required=True)
    d = sub.add_parser("drift")
    d.add_argument("--video", required=True)
    d.add_argument("--motion", required=True)
    d.add_argument("--tracks", default=None)
    d.add_argument("--lags", default="30,60")
    a = ap.parse_args()

    if a.cmd == "motion":
        r = estimate_motion(a.video, a.tracks, a.keyframe_interval)
        np.savez(a.out, G=r["G"], kfs=r["kfs"], failed_keyframe_pairs=r["failed_keyframe_pairs"],
                 runtime_sec=r["runtime_sec"], total_frames=r["total_frames"])
        print(f"{a.out}: {r['total_frames']} frames, {len(r['kfs'])} keyframes, "
              f"{len(r['failed_keyframe_pairs'])} keyframe pairs fell back to the consecutive chain, "
              f"{r['consecutive_failures']} consecutive pairs failed, {r['runtime_sec']:.1f}s")
    elif a.cmd == "calibrate":
        spec = json.load(open(a.points))
        H, rms = calibrate_reference(spec["points"])
        json.dump(dict(ref_frame=spec.get("ref_frame", 0), H_ref=H.tolist(), rms_m=round(rms, 4),
                       n_points=len(spec["points"])), open(a.out, "w"), indent=1)
        print(f"{a.out}: H_ref from {len(spec['points'])} points, RMS {rms:.3f} m")
    elif a.cmd == "project":
        G = np.load(a.motion)["G"]
        cal = json.load(open(a.calib))
        M = image_to_pitch(G, np.array(cal["H_ref"]), cal.get("ref_frame", 0))
        T = json.load(open(a.tracks))
        for i, fr in enumerate(T["frames"]):
            t = min(fr.get("win_frame", i), len(M) - 1)
            for tr in fr["tracks"]:
                x1, y1, x2, y2 = tr["bbox"]
                X, Y = project_points([[(x1 + x2) / 2.0, y2]], M[t])[0]
                tr["pitch_xy_m"] = [round(float(X), 2), round(float(Y), 2)]
        json.dump(T, open(a.out, "w"))
        print(f"{a.out}: pitch coordinates added (foot point = middle of bottom edge)")
    elif a.cmd == "drift":
        G = np.load(a.motion)["G"]
        for lag in [int(v) for v in a.lags.split(",")]:
            print(window_drift(a.video, G, a.tracks, lag))


if __name__ == "__main__":
    main()
