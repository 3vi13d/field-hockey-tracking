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
  3. White-line pitch calibration (white_lines, filter_off_pitch). Each clip fits a per-frame
     image-to-pitch homography to its own painted 5-yard lines, football sidelines and NFHS hash rows
     on a 100 x 60 yd field hockey pitch, then projects track foot points to pitch yards and drops
     boxes outside the pitch polygon plus a margin. See docs/pitch_homography.md.
  4. Optional manual venue calibration. A small JSON file lists known field-plane correspondences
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
  python src/pitch_homography.py white_lines --video clip.mp4 --anchor_yard 25 --anchor_uv 993,787 --out pitch_H.npz
  python src/pitch_homography.py filter_off_pitch --tracks tracks_stitched.json --homography pitch_H.npz --out tracks_pitch.json
"""
import argparse
import json
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares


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


# ---------------------------------------------------------------- white-line pitch homography

# ---------------------------------------------------------------------------
# Confirmed Home Pitch Geometry (NFHS football + regulation 100x60 yd FH)
# ---------------------------------------------------------------------------
YD_TO_M = 0.9144
FB_W_YD = 160.0 / 3.0               # 53.3333 yd = 48.768 m
Y_NEAR_HASH_YD = FB_W_YD / 3.0      # 17.7778 yd
Y_FAR_HASH_YD = 2.0 * FB_W_YD / 3.0 # 35.5556 yd

FH_X_MIN_YD = 0.0
FH_X_MAX_YD = 100.0
FH_Y_MIN_YD = -10.0 / 3.0           # -3.3333 yd (10 ft outside near football sideline)
FH_Y_MAX_YD = FB_W_YD + 10.0 / 3.0  # 56.6667 yd (10 ft outside far football sideline)

GOAL_HALF_W_YD = 2.0                # 4-yd goal mouth
GOAL_CENTER_Y_YD = FB_W_YD / 2.0    # 26.6667 yd
CIRCLE_INNER_R_YD = 16.0
CIRCLE_OUTER_R_YD = 21.0

# Scoreboard mask in top-left of 1920x1080 broadcast frame
SCOREBOARD_RECT = (0, 0, 500, 260)  # x1, y1, x2, y2


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def project_pts(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Project Nx2 points using 3x3 homography H."""
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[None, :]
    ones = np.ones((len(pts), 1), dtype=np.float64)
    p = np.hstack([pts, ones]) @ H.T
    return p[:, :2] / p[:, 2:3]


def pitch_yd_to_m_H(H_img_to_yd: np.ndarray) -> np.ndarray:
    """Convert H (img -> pitch yards) to H (img -> pitch metres)."""
    S = np.diag([YD_TO_M, YD_TO_M, 1.0])
    H_m = S @ H_img_to_yd
    return H_m / H_m[2, 2]


def get_turf_mask_fast(frame_bgr: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """Fast green turf mask (largest connected component, scoreboard masked out)."""
    h, w = frame_bgr.shape[:2]
    if scale != 1.0:
        small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = frame_bgr
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([28, 30, 30], np.uint8), np.array([98, 255, 255], np.uint8))
    # Mask top sky/trees area? Better: connected components after small open/close so trees don't bridge
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    # Keep largest component (always the playing turf)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_lbl > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(lbl == largest, 255, 0).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cv2.drawContours(mask, cnts, -1, 255, thickness=cv2.FILLED)
    sx1, sy1, sx2, sy2 = [int(round(v * scale)) for v in SCOREBOARD_RECT]
    mask[sy1:sy2, sx1:sx2] = 0
    return mask


# ---------------------------------------------------------------------------
# White-paint line response & sub-pixel ridge sampling
# ---------------------------------------------------------------------------
def compute_line_maps(frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (tophat_f32, white_mask_bool, turf_mask_full) at full resolution."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tophat = gray - cv2.blur(gray, (17, 17))
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    S = hsv[..., 1]
    V = hsv[..., 2]

    turf_s = get_turf_mask_fast(frame_bgr, scale=0.25)
    turf_full = cv2.resize(turf_s, (w, h), interpolation=cv2.INTER_NEAREST)
    # Slight dilation to keep border sidelines
    turf_dil = cv2.dilate(turf_full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0

    white = (S < 80) & (V > 135) & (tophat > 8.0) & turf_dil
    x1, y1, x2, y2 = SCOREBOARD_RECT
    white[y1:y2, x1:x2] = False
    return tophat, white, turf_full


def sample_line_peaks(
    tophat: np.ndarray,
    white: np.ndarray,
    H_yd_to_img: np.ndarray,
    p0_yd: Tuple[float, float],
    p1_yd: Tuple[float, float],
    n_samples: int,
    search_px: int,
    min_tophat: float = 10.0,
    max_width: int = 15,
) -> np.ndarray:
    """Sample sub-pixel white-line peaks along a projected pitch segment."""
    h, w = tophat.shape
    ts = np.linspace(0.02, 0.98, n_samples)
    xs = p0_yd[0] + ts * (p1_yd[0] - p0_yd[0])
    ys = p0_yd[1] + ts * (p1_yd[1] - p0_yd[1])
    pts_img = project_pts(H_yd_to_img, np.column_stack([xs, ys]))

    margin = search_px + 4
    sx1, sy1, sx2, sy2 = SCOREBOARD_RECT
    valid = (
        (pts_img[:, 0] >= margin) & (pts_img[:, 0] < w - margin) &
        (pts_img[:, 1] >= margin) & (pts_img[:, 1] < h - margin) &
        ~((pts_img[:, 0] < sx2 + 8) & (pts_img[:, 1] < sy2 + 8))
    )
    pts_img = pts_img[valid]
    if len(pts_img) < 3:
        return np.empty((0, 2), dtype=np.float64)

    d = pts_img[-1] - pts_img[0]
    norm_d = np.hypot(d[0], d[1])
    if norm_d < 5.0:
        return np.empty((0, 2), dtype=np.float64)
    nx, ny = -d[1] / norm_d, d[0] / norm_d

    offsets = np.arange(-search_px, search_px + 1, dtype=np.float64)
    us = np.clip(np.rint(pts_img[:, 0:1] + offsets[None, :] * nx).astype(np.int32), 0, w - 1)
    vs = np.clip(np.rint(pts_img[:, 1:2] + offsets[None, :] * ny).astype(np.int32), 0, h - 1)

    vals = tophat[vs, us]
    wmask = white[vs, us]
    scores = np.where(wmask, vals, -1e6)

    best_idx = np.argmax(scores, axis=1)
    best_val = scores[np.arange(len(pts_img)), best_idx]
    white_counts = wmask.sum(axis=1)
    ok = (best_val >= min_tophat) & (white_counts <= max_width)
    if not np.any(ok):
        return np.empty((0, 2), dtype=np.float64)

    detected = []
    for i in np.where(ok)[0]:
        j = int(best_idx[i])
        delta = 0.0
        if 0 < j < len(offsets) - 1:
            y_m, y_0, y_p = vals[i, j - 1], vals[i, j], vals[i, j + 1]
            denom = (y_m - 2.0 * y_0 + y_p)
            if abs(denom) > 1e-6:
                delta = np.clip(0.5 * (y_m - y_p) / denom, -0.5, 0.5)
        off = offsets[j] + delta
        detected.append((pts_img[i, 0] + off * nx, pts_img[i, 1] + off * ny))
    return np.array(detected, dtype=np.float64)


def collect_white_line_correspondences(
    tophat: np.ndarray,
    white: np.ndarray,
    H_yd_to_img: np.ndarray,
    search_px: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect (img_pts Nx2, pitch_lines Nx3 [a,b,c], weights N) for all visible lines."""
    all_pts, all_lines, all_w = [], [], []

    # 1. Every 5-yard line X = x_yd
    for x_yd in range(0, 105, 5):
        pts = sample_line_peaks(
            tophat, white, H_yd_to_img,
            (float(x_yd), 0.0), (float(x_yd), FB_W_YD),
            n_samples=60, search_px=search_px, min_tophat=10.0, max_width=14,
        )
        if len(pts) >= 5:
            all_pts.append(pts)
            all_lines.append(np.tile([1.0, 0.0, -float(x_yd)], (len(pts), 1)))
            all_w.append(np.ones(len(pts), dtype=np.float64))

    # 2. Far white football sideline Y = FB_W_YD
    pts_far = sample_line_peaks(
        tophat, white, H_yd_to_img,
        (0.0, FB_W_YD), (100.0, FB_W_YD),
        n_samples=160, search_px=search_px, min_tophat=10.0, max_width=16,
    )
    if len(pts_far) >= 8:
        all_pts.append(pts_far)
        all_lines.append(np.tile([0.0, 1.0, -FB_W_YD], (len(pts_far), 1)))
        all_w.append(np.full(len(pts_far), 1.8, dtype=np.float64))

    # 3. Near white football sideline Y = 0
    pts_near = sample_line_peaks(
        tophat, white, H_yd_to_img,
        (0.0, 0.0), (100.0, 0.0),
        n_samples=160, search_px=search_px, min_tophat=10.0, max_width=18,
    )
    if len(pts_near) >= 8:
        all_pts.append(pts_near)
        all_lines.append(np.tile([0.0, 1.0, 0.0], (len(pts_near), 1)))
        all_w.append(np.full(len(pts_near), 1.8, dtype=np.float64))

    # 4. Near & Far hash rows at 1-yd dashes
    h, w = tophat.shape
    margin = search_px + 4
    sx1, sy1, sx2, sy2 = SCOREBOARD_RECT
    dash_xs = np.array([float(x) for x in range(1, 100) if x % 5 != 0], dtype=np.float64)
    for y_hash in (Y_NEAR_HASH_YD, Y_FAR_HASH_YD):
        pts_img = project_pts(H_yd_to_img, np.column_stack([dash_xs, np.full_like(dash_xs, y_hash)]))
        valid = (
            (pts_img[:, 0] >= margin) & (pts_img[:, 0] < w - margin) &
            (pts_img[:, 1] >= margin) & (pts_img[:, 1] < h - margin) &
            ~((pts_img[:, 0] < sx2 + 8) & (pts_img[:, 1] < sy2 + 8))
        )
        pts_v = pts_img[valid]
        if len(pts_v) >= 4:
            d = pts_v[-1] - pts_v[0]
            nd = np.hypot(d[0], d[1])
            if nd > 5.0:
                nx, ny = -d[1] / nd, d[0] / nd
                offsets = np.arange(-search_px, search_px + 1, dtype=np.float64)
                us = np.clip(np.rint(pts_v[:, 0:1] + offsets[None, :] * nx).astype(np.int32), 0, w - 1)
                vs = np.clip(np.rint(pts_v[:, 1:2] + offsets[None, :] * ny).astype(np.int32), 0, h - 1)
                vals = tophat[vs, us]
                wmask = white[vs, us]
                scores = np.where(wmask, vals, -1e6)
                bi = np.argmax(scores, axis=1)
                bv = scores[np.arange(len(pts_v)), bi]
                wc = wmask.sum(axis=1)
                ok = (bv >= 10.0) & (wc <= 10)
                det = []
                for i in np.where(ok)[0]:
                    j = int(bi[i])
                    delta = 0.0
                    if 0 < j < len(offsets) - 1:
                        ym, y0, yp = vals[i, j - 1], vals[i, j], vals[i, j + 1]
                        den = ym - 2.0 * y0 + yp
                        if abs(den) > 1e-6:
                            delta = np.clip(0.5 * (ym - yp) / den, -0.5, 0.5)
                    off = offsets[j] + delta
                    det.append((pts_v[i, 0] + off * nx, pts_v[i, 1] + off * ny))
                if len(det) >= 4:
                    det_arr = np.array(det, dtype=np.float64)
                    all_pts.append(det_arr)
                    all_lines.append(np.tile([0.0, 1.0, -y_hash], (len(det_arr), 1)))
                    all_w.append(np.full(len(det_arr), 1.4, dtype=np.float64))

    if not all_pts:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        )
    return np.vstack(all_pts), np.vstack(all_lines), np.concatenate(all_w)


def line_pixel_residuals(H_img_to_yd: np.ndarray, pts_img: np.ndarray, pitch_lines: np.ndarray) -> np.ndarray:
    """Exact signed perpendicular image-pixel distance from pts_img to projected pitch_lines."""
    l_img = pitch_lines @ H_img_to_yd
    num = l_img[:, 0] * pts_img[:, 0] + l_img[:, 1] * pts_img[:, 1] + l_img[:, 2]
    den = np.hypot(l_img[:, 0], l_img[:, 1]) + 1e-12
    return num / den


def refine_homography_to_lines(
    frame_bgr: np.ndarray,
    H_img_to_yd_init: np.ndarray,
    search_schedule: Tuple[int, ...] = (12, 6),
    f_scale: float = 1.5,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Refine H_img_to_yd directly against painted white lines in frame_bgr."""
    tophat, white, _ = compute_line_maps(frame_bgr)
    H_cur = H_img_to_yd_init / H_img_to_yd_init[2, 2]
    stats = {"n_pts": 0, "n_inliers_5px": 0, "median_px": 999.0, "rms_px": 999.0}

    T_norm = np.array([[1.0 / 960.0, 0.0, -1.0],
                       [0.0, 1.0 / 540.0, -1.0],
                       [0.0, 0.0, 1.0]], dtype=np.float64)
    T_inv = np.linalg.inv(T_norm)

    for search_px in search_schedule:
        H_yd_to_img = np.linalg.inv(H_cur)
        pts_img, pitch_lines, weights = collect_white_line_correspondences(
            tophat, white, H_yd_to_img, search_px=search_px
        )
        if len(pts_img) < 25:
            break
        n_x = int(np.sum(np.abs(pitch_lines[:, 0]) > 0.5))
        n_y = int(np.sum(np.abs(pitch_lines[:, 1]) > 0.5))
        if n_x < 10 or n_y < 10:
            break

        H_n0 = H_cur @ T_inv
        H_n0 = H_n0 / H_n0[2, 2]
        x0 = H_n0.ravel()[:8]
        sqrt_w = np.sqrt(weights)

        def fun(x):
            Hn = np.append(x, 1.0).reshape(3, 3)
            H = Hn @ T_norm
            return sqrt_w * line_pixel_residuals(H, pts_img, pitch_lines)

        res = least_squares(fun, x0, method="trf", loss="soft_l1", f_scale=f_scale, max_nfev=60)
        Hn_opt = np.append(res.x, 1.0).reshape(3, 3)
        H_opt = Hn_opt @ T_norm
        H_opt = H_opt / H_opt[2, 2]

        r_abs = np.abs(line_pixel_residuals(H_opt, pts_img, pitch_lines))
        med = float(np.median(r_abs))
        inliers = r_abs[r_abs < 5.0]
        rms = float(np.sqrt(np.mean(inliers ** 2))) if len(inliers) else float(np.sqrt(np.mean(r_abs ** 2)))
        if med < 5.0 and len(inliers) >= 20:
            H_cur = H_opt
            stats = {
                "n_pts": int(len(pts_img)),
                "n_inliers_5px": int(len(inliers)),
                "median_px": round(med, 3),
                "rms_px": round(rms, 3),
            }
    return H_cur, stats


# ---------------------------------------------------------------------------
# Independent Keyframe-0 Automatic Initializer (no shared camera pose!)
# ---------------------------------------------------------------------------
def _detect_far_sideline(frame_bgr: np.ndarray, turf_full: np.ndarray) -> Tuple[float, float]:
    """Detect far white football sideline y = m*x + c inside the top band of the turf mask."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    v_tophat = gray - cv2.blur(gray, (1, 15))
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    S, V = hsv[..., 1], hsv[..., 2]
    h_white = (S < 80) & (V > 140) & (v_tophat > 12.0)

    sx1, sy1, sx2, sy2 = SCOREBOARD_RECT
    pts = []
    for x in range(sx2 + 20, w - 20, 4):
        ys = np.where(turf_full[:, x] > 0)[0]
        if len(ys) < 80:
            continue
        yt = int(ys[0])
        # Far white football sideline is right at or 10..60 px below the top edge of the turf
        lo, hi = max(0, yt - 10), min(h, yt + 65)
        col = np.where(h_white[lo:hi, x])[0]
        if len(col):
            splits = np.where(np.diff(col) > 3)[0] + 1
            for grp in np.split(col, splits):
                if len(grp) <= 14:
                    pts.append((float(x), float(lo + np.median(grp))))
    pts = np.array(pts, dtype=np.float64)
    rng = np.random.default_rng(42)
    best = (0, 0.0, 0.0)
    for _ in range(2500):
        i, j = rng.choice(len(pts), 2, replace=False)
        if abs(pts[i, 0] - pts[j, 0]) < 250:
            continue
        m = (pts[j, 1] - pts[i, 1]) / (pts[j, 0] - pts[i, 0])
        if abs(m) > 0.25:
            continue
        c = pts[i, 1] - m * pts[i, 0]
        inl = np.abs(pts[:, 1] - (m * pts[:, 0] + c)) < 3.0
        cnt = int(inl.sum())
        if cnt > best[0]:
            best = (cnt, m, c)
    _, m, c = best
    inl = np.abs(pts[:, 1] - (m * pts[:, 0] + c)) < 3.0
    m, c = np.polyfit(pts[inl, 0], pts[inl, 1], 1)
    return float(m), float(c)


def _detect_yard_lines(
    frame_bgr: np.ndarray, turf_full: np.ndarray, m_fs: float, c_fs: float
) -> List[Tuple[float, float]]:
    """Detect 5-yard lines as x = a + b*y, sorted left-to-right at the far sideline."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h_tophat = gray - cv2.blur(gray, (21, 1))
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    S, V = hsv[..., 1], hsv[..., 2]
    mask = ((S < 75) & (V > 140) & (h_tophat > 12.0) & (turf_full > 0)).astype(np.uint8) * 255
    yy, xx = np.mgrid[0:h, 0:w]
    mask[yy < (m_fs * xx + c_fs + 8)] = 0
    sx1, sy1, sx2, sy2 = SCOREBOARD_RECT
    mask[sy1:sy2, sx1:sx2] = 0

    segs = cv2.HoughLinesP(mask, 1, np.pi / 360.0, threshold=70, minLineLength=90, maxLineGap=40)
    if segs is None:
        return []

    cand = []
    for x1, y1, x2, y2 in segs[:, 0]:
        dy = y2 - y1
        if abs(dy) < 40:
            continue
        dx = x2 - x1
        b = dx / float(dy)
        if abs(b) > 7.5:
            continue
        a = x1 - b * y1
        denom = 1.0 - m_fs * b
        if abs(denom) < 1e-4:
            continue
        y_fs = (c_fs + m_fs * a) / denom
        x_fs = a + b * y_fs
        length = float(np.hypot(dx, dy))
        cand.append((x_fs, a, b, x1, y1, x2, y2, length))

    cand.sort(key=lambda t: t[0])
    clusters = []
    for x_fs, a, b, x1, y1, x2, y2, length in cand:
        placed = False
        for cl in clusters:
            if abs(x_fs - cl["x_fs"]) < 35.0 and abs(b - cl["b"]) < 0.45:
                cl["pts"].extend([(x1, y1), (x2, y2)])
                cl["len"] += length
                cl["x_fs_list"].append((x_fs, b))
                cl["x_fs"] = float(np.mean([p[0] for p in cl["x_fs_list"]]))
                cl["b"] = float(np.mean([p[1] for p in cl["x_fs_list"]]))
                placed = True
                break
        if not placed:
            clusters.append({
                "x_fs": x_fs, "b": b, "len": length,
                "pts": [(x1, y1), (x2, y2)], "x_fs_list": [(x_fs, b)]
            })

    lines = []
    for cl in clusters:
        if cl["len"] < 140:
            continue
        pts = np.array(cl["pts"], dtype=np.float64)
        b, a = np.polyfit(pts[:, 1], pts[:, 0], 1)
        y_fs = (c_fs + m_fs * a) / (1.0 - m_fs * b)
        x_fs = a + b * y_fs
        lines.append((x_fs, float(a), float(b), cl["len"]))

    lines.sort(key=lambda t: t[0])
    dedup = []
    for ln in lines:
        if dedup and abs(ln[0] - dedup[-1][0]) < 45.0:
            if ln[3] > dedup[-1][3]:
                dedup[-1] = ln
        else:
            dedup.append(ln)
    return [(a, b) for _, a, b, _ in dedup]


def initialize_keyframe_independently(
    frame_bgr: np.ndarray,
    anchor_yard_x: float,
    anchor_approx_u: float,
    anchor_approx_v: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Solve frame's homography completely independently from its own white lines."""
    tophat, white, turf_full = compute_line_maps(frame_bgr)
    m_fs, c_fs = _detect_far_sideline(frame_bgr, turf_full)
    ylines = _detect_yard_lines(frame_bgr, turf_full, m_fs, c_fs)
    if len(ylines) < 3:
        raise RuntimeError(f"Only detected {len(ylines)} yard lines on keyframe")

    def fs_inter(a, b):
        y = (c_fs + m_fs * a) / (1.0 - m_fs * b)
        return np.array([a + b * y, y], dtype=np.float64)

    fs_pts = [fs_inter(a, b) for a, b in ylines]

    # Identify anchor line closest to (anchor_approx_u, anchor_approx_v)
    dists = [abs((a + b * anchor_approx_v) - anchor_approx_u) for a, b in ylines]
    anchor_idx = int(np.argmin(dists))

    # Walk outward from anchor_idx enforcing strictly increasing slope b AND smooth spacing
    # (true parallel yard lines have monotonically increasing b = dx/dy as x_fs increases!)
    kept = [anchor_idx]
    for idx in range(anchor_idx + 1, len(ylines)):
        prev_i = kept[-1]
        db = ylines[idx][1] - ylines[prev_i][1]
        gap = np.linalg.norm(fs_pts[idx] - fs_pts[prev_i])
        if not (0.20 <= db <= 1.50) or not (80.0 <= gap <= 450.0):
            continue
        if len(kept) >= 2:
            prev_gap = np.linalg.norm(fs_pts[prev_i] - fs_pts[kept[-2]])
            if not (0.65 * prev_gap <= gap <= 1.55 * prev_gap):
                continue
        kept.append(idx)

    left = []
    cur = anchor_idx
    for idx in range(anchor_idx - 1, -1, -1):
        db = ylines[cur][1] - ylines[idx][1]
        gap = np.linalg.norm(fs_pts[cur] - fs_pts[idx])
        if not (0.20 <= db <= 1.50) or not (80.0 <= gap <= 450.0):
            continue
        if left:
            prev_gap = np.linalg.norm(fs_pts[cur] - fs_pts[left[-1]])
        elif len(kept) >= 2:
            prev_gap = np.linalg.norm(fs_pts[kept[1]] - fs_pts[kept[0]])
        else:
            prev_gap = gap
        if not (0.65 * prev_gap <= gap <= 1.55 * prev_gap):
            continue
        left.append(idx)
        cur = idx
    kept = list(reversed(left)) + kept

    if len(kept) < 3:
        raise RuntimeError(f"Only {len(kept)} perspective-consistent yard lines found")

    pos_anchor = kept.index(anchor_idx)
    sel_lines = [ylines[i] for i in kept]
    sel_yards = [anchor_yard_x + 5.0 * (k - pos_anchor) for k in range(len(kept))]
    sel_fs = [fs_pts[i] for i in kept]

    # Coarse 2D search for near-hash line (y_nh_mid, m_nh) scored on FH + NH + NS
    h, w = frame_bgr.shape[:2]
    y_fs_mid = m_fs * (w * 0.5) + c_fs
    w_score = np.where(white, np.clip(tophat, 0, 50), 0.0).astype(np.float32)
    w_score_blur = cv2.GaussianBlur(w_score, (17, 17), 4.0)
    # Sample specifically at 1-yd hash dash positions (skipping 5-yd lines)
    x_lo, x_hi = int(np.floor(min(sel_yards))), int(np.ceil(max(sel_yards)))
    dash_test = np.array([float(x) for x in range(max(1, x_lo), min(100, x_hi)) if x % 5 != 0], dtype=np.float64)

    best_score = -1.0
    best_H = None
    for dy_nh in range(220, 520, 8):
        y_nh_mid = y_fs_mid + dy_nh
        if y_nh_mid > h - 30:
            continue
        for dm in np.linspace(-0.08, 0.12, 17):
            m_nh = m_fs + dm
            c_nh = y_nh_mid - m_nh * (w * 0.5)
            src, dst = [], []
            ok_geom = True
            for (a, b), x_yd, p_fs in zip(sel_lines, sel_yards, sel_fs):
                den = 1.0 - m_nh * b
                if abs(den) < 1e-4:
                    ok_geom = False
                    break
                y_i = (c_nh + m_nh * a) / den
                x_i = a + b * y_i
                src.append(p_fs)
                dst.append([x_yd, FB_W_YD])
                src.append([x_i, y_i])
                dst.append([x_yd, Y_NEAR_HASH_YD])
            if not ok_geom or len(src) < 6:
                continue
            H_cand, _ = cv2.findHomography(np.array(src, np.float64), np.array(dst, np.float64), 0)
            if H_cand is None or not np.all(np.isfinite(H_cand)):
                continue
            try:
                H_inv = np.linalg.inv(H_cand)
            except np.linalg.LinAlgError:
                continue
            xs_test = dash_test if len(dash_test) >= 6 else np.linspace(min(sel_yards), max(sel_yards), 50)
            # Require BOTH far hash and near hash to sit on real white dashes (prevents 2x Y-compression)
            p_fh = project_pts(H_inv, np.column_stack([xs_test, np.full_like(xs_test, Y_FAR_HASH_YD)]))
            p_nh = project_pts(H_inv, np.column_stack([xs_test, np.full_like(xs_test, Y_NEAR_HASH_YD)]))
            inb_fh = (p_fh[:, 0] >= 10) & (p_fh[:, 0] < w - 10) & (p_fh[:, 1] >= 10) & (p_fh[:, 1] < h - 10)
            inb_nh = (p_nh[:, 0] >= 10) & (p_nh[:, 0] < w - 10) & (p_nh[:, 1] >= 10) & (p_nh[:, 1] < h - 10)
            if np.sum(inb_fh) < 5 or np.sum(inb_nh) < 5:
                continue
            sc_fh = float(np.mean(w_score_blur[p_fh[inb_fh, 1].astype(np.int32), p_fh[inb_fh, 0].astype(np.int32)]))
            sc_nh = float(np.mean(w_score_blur[p_nh[inb_nh, 1].astype(np.int32), p_nh[inb_nh, 0].astype(np.int32)]))
            sc = 2.0 * min(sc_fh, sc_nh) + 0.5 * (sc_fh + sc_nh)
            p_ns = project_pts(H_inv, np.column_stack([xs_test, np.zeros_like(xs_test)]))
            inb_ns = (p_ns[:, 0] >= 10) & (p_ns[:, 0] < w - 10) & (p_ns[:, 1] >= 10) & (p_ns[:, 1] < h - 10)
            if np.sum(inb_ns) >= 5:
                sc += 0.6 * float(np.mean(w_score_blur[p_ns[inb_ns, 1].astype(np.int32), p_ns[inb_ns, 0].astype(np.int32)]))
            if sc > best_score:
                best_score = sc
                best_H = H_cand

    if best_H is None:
        raise RuntimeError("Coarse keyframe homography search failed")

    # Fine nonlinear exact-pixel refinement directly against all white lines + hashes
    H_ref, stats = refine_homography_to_lines(
        frame_bgr, best_H, search_schedule=(16, 9, 5), f_scale=1.5
    )
    return H_ref, stats


# ---------------------------------------------------------------------------
# Frame-to-frame optical flow + RANSAC propagation + periodic re-anchoring
# ---------------------------------------------------------------------------
def estimate_step_homography(
    prev_gray_s: np.ndarray,
    curr_gray_s: np.ndarray,
    turf_mask_s: np.ndarray,
    scale: float = 0.5,
) -> Tuple[Optional[np.ndarray], float, int]:
    """Estimate H_curr_to_prev at full resolution using turf-masked sparse LK + RANSAC."""
    pts0 = cv2.goodFeaturesToTrack(
        prev_gray_s, maxCorners=300, qualityLevel=0.01, minDistance=18, mask=turf_mask_s
    )
    if pts0 is None or len(pts0) < 15:
        return None, 999.0, 0

    pts1, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray_s, curr_gray_s, pts0, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    ok = (status.ravel() == 1)
    if int(ok.sum()) < 12:
        return None, 999.0, 0

    p0 = pts0[ok, 0, :] / scale
    p1 = pts1[ok, 0, :] / scale
    H_step, inl = cv2.findHomography(p1, p0, cv2.RANSAC, ransacReprojThreshold=2.0)
    if H_step is None or inl is None:
        return None, 999.0, 0
    n_inl = int(inl.sum())
    if n_inl < 10:
        return None, 999.0, n_inl

    p0_pred = project_pts(H_step, p1[inl.ravel() == 1])
    err = float(np.median(np.linalg.norm(p0_pred - p0[inl.ravel() == 1], axis=1)))
    return H_step, err, n_inl


def blend_homographies(H_a: np.ndarray, H_b: np.ndarray, alpha: float) -> np.ndarray:
    """Smoothly blend two close homographies via normalized linear blend."""
    Ha = H_a / H_a[2, 2]
    Hb = H_b / H_b[2, 2]
    H = (1.0 - alpha) * Ha + alpha * Hb
    return H / H[2, 2]


def track_clip_homographies(
    video_path: str,
    anchor_yard_x: float,
    anchor_approx_u: float,
    anchor_approx_v: float,
    reanchor_interval: int = 15,
    flow_scale: float = 0.5,
) -> Dict:
    """Run full per-frame homography tracking on a clip with timing stats."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    Hs_img_to_yd = np.zeros((n_frames, 3, 3), dtype=np.float64)
    per_frame_ms = np.zeros(n_frames, dtype=np.float64)
    keyframe_stats = {}

    t_total_0 = time.perf_counter()

    # Frame 0: independent keyframe anchor
    t0 = time.perf_counter()
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Failed to read frame 0")
    H0, st0 = initialize_keyframe_independently(frame, anchor_yard_x, anchor_approx_u, anchor_approx_v)
    Hs_img_to_yd[0] = H0
    keyframe_stats[0] = st0
    prev_gray_s = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (int(w * flow_scale), int(h * flow_scale)))
    turf_mask_s = get_turf_mask_fast(frame, scale=flow_scale)
    per_frame_ms[0] = (time.perf_counter() - t0) * 1000.0

    last_anchor_idx = 0
    for idx in range(1, n_frames):
        tf0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            Hs_img_to_yd[idx] = Hs_img_to_yd[idx - 1]
            per_frame_ms[idx] = (time.perf_counter() - tf0) * 1000.0
            continue

        curr_gray_s = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (int(w * flow_scale), int(h * flow_scale)))
        if idx % 10 == 0:
            turf_mask_s = get_turf_mask_fast(frame, scale=flow_scale)

        H_step, step_err, n_inl = estimate_step_homography(prev_gray_s, curr_gray_s, turf_mask_s, scale=flow_scale)
        if H_step is not None and step_err < 3.0:
            H_pred = Hs_img_to_yd[idx - 1] @ H_step
            H_pred = H_pred / H_pred[2, 2]
        else:
            H_pred = Hs_img_to_yd[idx - 1].copy()

        need_reanchor = (
            (idx - last_anchor_idx) >= reanchor_interval
            or idx == n_frames - 1
            or (step_err >= 1.5)
        )
        if need_reanchor:
            H_ref, st = refine_homography_to_lines(frame, H_pred, search_schedule=(10, 5), f_scale=1.5)
            if st.get("median_px", 999.0) < 3.0 and st.get("n_inliers_5px", 0) >= 30:
                Hs_img_to_yd[idx] = H_ref
                keyframe_stats[idx] = st
                span = idx - last_anchor_idx
                if span > 1:
                    H_corr = H_ref @ np.linalg.inv(H_pred)
                    H_corr = H_corr / H_corr[2, 2]
                    I3 = np.eye(3, dtype=np.float64)
                    for j in range(last_anchor_idx + 1, idx):
                        alpha = float(j - last_anchor_idx) / float(span)
                        C_j = blend_homographies(I3, H_corr, alpha)
                        Hj = C_j @ Hs_img_to_yd[j]
                        Hs_img_to_yd[j] = Hj / Hj[2, 2]
                last_anchor_idx = idx
            else:
                Hs_img_to_yd[idx] = H_pred
        else:
            Hs_img_to_yd[idx] = H_pred

        prev_gray_s = curr_gray_s
        per_frame_ms[idx] = (time.perf_counter() - tf0) * 1000.0

    cap.release()
    total_s = time.perf_counter() - t_total_0
    Hs_img_to_m = np.array([pitch_yd_to_m_H(H) for H in Hs_img_to_yd], dtype=np.float64)

    return {
        "video": video_path,
        "n_frames": n_frames,
        "fps": fps,
        "width": w,
        "height": h,
        "H_img_to_pitch_yd": Hs_img_to_yd,
        "H_img_to_pitch_m": Hs_img_to_m,
        "keyframe_stats": keyframe_stats,
        "per_frame_ms": per_frame_ms,
        "total_s": total_s,
        "p50_ms": float(np.percentile(per_frame_ms, 50)),
        "p95_ms": float(np.percentile(per_frame_ms, 95)),
    }


def evaluate_frame_white_line_error(frame_bgr: np.ndarray, H_img_to_yd: np.ndarray, search_px: int = 8) -> Dict[str, float]:
    """Measure median and RMS perpendicular pixel error against painted white lines."""
    tophat, white, _ = compute_line_maps(frame_bgr)
    H_yd_to_img = np.linalg.inv(H_img_to_yd)
    pts_img, pitch_lines, _ = collect_white_line_correspondences(tophat, white, H_yd_to_img, search_px=search_px)
    if len(pts_img) == 0:
        return {"n_pts": 0, "n_inliers_5px": 0, "median_px": 999.0, "rms_px": 999.0}
    r = np.abs(line_pixel_residuals(H_img_to_yd, pts_img, pitch_lines))
    inl = r[r < 5.0]
    return {
        "n_pts": int(len(pts_img)),
        "n_inliers_5px": int(len(inl)),
        "median_px": round(float(np.median(r)), 3),
        "rms_px": round(float(np.sqrt(np.mean(inl ** 2))) if len(inl) else float(np.sqrt(np.mean(r ** 2))), 3),
    }


def draw_pitch_overlay(frame_bgr: np.ndarray, H_img_to_yd: np.ndarray, title: str = "") -> np.ndarray:
    """Draw 100x60 yd field hockey pitch + NFHS yard lines + 16/21 yd shooting circles."""
    ov = frame_bgr.copy()
    h, w = ov.shape[:2]
    H_inv = np.linalg.inv(H_img_to_yd)

    def draw_seg(p0, p1, color, thickness=2, n=60, dashed=False):
        ts = np.linspace(0.0, 1.0, n)
        xs = p0[0] + ts * (p1[0] - p0[0])
        ys = p0[1] + ts * (p1[1] - p0[1])
        pts = project_pts(H_inv, np.column_stack([xs, ys]))
        inb = (pts[:, 0] > -200) & (pts[:, 0] < w + 200) & (pts[:, 1] > -200) & (pts[:, 1] < h + 200)
        if np.sum(inb) < 2:
            return
        if not dashed:
            idx = np.where(inb)[0]
            splits = np.where(np.diff(idx) > 1)[0] + 1
            for run in np.split(idx, splits):
                if len(run) >= 2:
                    cv2.polylines(ov, [np.rint(pts[run]).astype(np.int32)], False, color, thickness, cv2.LINE_AA)
        else:
            for k in range(0, len(pts) - 1, 2):
                if inb[k] and inb[k + 1]:
                    cv2.line(ov, tuple(np.rint(pts[k]).astype(np.int32)),
                             tuple(np.rint(pts[k + 1]).astype(np.int32)), color, thickness, cv2.LINE_AA)

    for x_yd in range(0, 105, 5):
        col = (255, 220, 0) if x_yd in (0, 25, 50, 75, 100) else (255, 120, 40)
        th = 2 if x_yd in (0, 25, 50, 75, 100) else 1
        draw_seg((x_yd, 0.0), (x_yd, FB_W_YD), col, th)
        p_lbl = project_pts(H_inv, np.array([[float(x_yd), FB_W_YD - 1.5]]))[0]
        if 20 < p_lbl[0] < w - 60 and 30 < p_lbl[1] < h - 20:
            cv2.putText(ov, f"{x_yd}", (int(p_lbl[0]) - 12, int(p_lbl[1]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)

    draw_seg((0.0, FB_W_YD), (100.0, FB_W_YD), (255, 0, 255), 2)
    draw_seg((0.0, 0.0), (100.0, 0.0), (255, 0, 255), 2)
    draw_seg((0.0, Y_FAR_HASH_YD), (100.0, Y_FAR_HASH_YD), (220, 100, 220), 1, dashed=True)
    draw_seg((0.0, Y_NEAR_HASH_YD), (100.0, Y_NEAR_HASH_YD), (220, 100, 220), 1, dashed=True)

    draw_seg((0.0, FH_Y_MIN_YD), (100.0, FH_Y_MIN_YD), (0, 255, 0), 2)
    draw_seg((0.0, FH_Y_MAX_YD), (100.0, FH_Y_MAX_YD), (0, 255, 0), 2)
    draw_seg((0.0, FH_Y_MIN_YD), (0.0, FH_Y_MAX_YD), (0, 255, 0), 2)
    draw_seg((100.0, FH_Y_MIN_YD), (100.0, FH_Y_MAX_YD), (0, 255, 0), 2)

    for gx, sgn in ((0.0, 1.0), (100.0, -1.0)):
        for radius, is_dash in ((CIRCLE_INNER_R_YD, False), (CIRCLE_OUTER_R_YD, True)):
            draw_seg((gx + sgn * radius, GOAL_CENTER_Y_YD - GOAL_HALF_W_YD),
                     (gx + sgn * radius, GOAL_CENTER_Y_YD + GOAL_HALF_W_YD),
                     (0, 255, 100), 2, n=20, dashed=is_dash)
            for cy, a0, a1 in (
                (GOAL_CENTER_Y_YD - GOAL_HALF_W_YD, -np.pi / 2, 0.0),
                (GOAL_CENTER_Y_YD + GOAL_HALF_W_YD, 0.0, np.pi / 2),
            ):
                ang = np.linspace(a0, a1, 45)
                xs = gx + sgn * radius * np.cos(ang)
                ys = cy + radius * np.sin(ang)
                pts = project_pts(H_inv, np.column_stack([xs, ys]))
                inb = (pts[:, 0] > -200) & (pts[:, 0] < w + 200) & (pts[:, 1] > -200) & (pts[:, 1] < h + 200)
                if np.sum(inb) < 2:
                    continue
                if not is_dash:
                    idx = np.where(inb)[0]
                    splits = np.where(np.diff(idx) > 1)[0] + 1
                    for run in np.split(idx, splits):
                        if len(run) >= 2:
                            cv2.polylines(ov, [np.rint(pts[run]).astype(np.int32)], False, (0, 255, 100), 2, cv2.LINE_AA)
                else:
                    for k in range(0, len(pts) - 1, 2):
                        if inb[k] and inb[k + 1]:
                            cv2.line(ov, tuple(np.rint(pts[k]).astype(np.int32)),
                                     tuple(np.rint(pts[k + 1]).astype(np.int32)), (0, 255, 100), 2, cv2.LINE_AA)

    for x_cone in (0.0, 25.0, 50.0, 75.0, 100.0):
        pc = project_pts(H_inv, np.array([[x_cone, FH_Y_MAX_YD]]))[0]
        if 15 < pc[0] < w - 15 and 15 < pc[1] < h - 15:
            cv2.circle(ov, (int(round(pc[0])), int(round(pc[1]))), 14, (0, 0, 255), 3, cv2.LINE_AA)

    if title:
        cv2.rectangle(ov, (510, 10), (1900, 56), (0, 0, 0), -1)
        cv2.putText(ov, title, (520, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    return ov


# ---------------------------------------------------------------------------
# Pitch polygon: off-pitch filtering and shooting-circle membership
# ---------------------------------------------------------------------------
def yards_to_metres(yd):
    """Convert yards (scalar or array) to metres."""
    return np.asarray(yd, dtype=np.float64) * YD_TO_M if not np.isscalar(yd) else float(yd) * YD_TO_M


def metres_to_yards(m):
    """Convert metres (scalar or array) to yards."""
    return np.asarray(m, dtype=np.float64) / YD_TO_M if not np.isscalar(m) else float(m) / YD_TO_M


def pitch_polygon_yd(margin_yd: float = 0.0) -> np.ndarray:
    """Corners of the 100 x 60 yd field hockey pitch, expanded by margin_yd on every side."""
    x0, x1 = FH_X_MIN_YD - margin_yd, FH_X_MAX_YD + margin_yd
    y0, y1 = FH_Y_MIN_YD - margin_yd, FH_Y_MAX_YD + margin_yd
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def in_pitch_polygon(pts_yd: np.ndarray, margin_yd: float = 0.0) -> np.ndarray:
    """Boolean mask: Nx2 pitch points (yards) inside the pitch polygon plus margin_yd."""
    p = np.asarray(pts_yd, dtype=np.float64).reshape(-1, 2)
    return (
        (p[:, 0] >= FH_X_MIN_YD - margin_yd) & (p[:, 0] <= FH_X_MAX_YD + margin_yd)
        & (p[:, 1] >= FH_Y_MIN_YD - margin_yd) & (p[:, 1] <= FH_Y_MAX_YD + margin_yd)
    )


def in_shooting_circle(pts_yd: np.ndarray, end: str = "left") -> np.ndarray:
    """Boolean mask: Nx2 pitch points (yards) inside the 16 yd shooting circle (D) at one end.

    The D is the 4 yd goal mouth extended 16 yd into the pitch, closed by quarter circles of
    radius 16 yd centred on each goal post.
    """
    if end not in ("left", "right"):
        raise ValueError("end must be 'left' or 'right'")
    p = np.asarray(pts_yd, dtype=np.float64).reshape(-1, 2)
    if end == "left":
        dx = p[:, 0] - FH_X_MIN_YD
    else:
        dx = FH_X_MAX_YD - p[:, 0]
    dy = np.maximum(np.abs(p[:, 1] - GOAL_CENTER_Y_YD) - GOAL_HALF_W_YD, 0.0)
    return (dx >= 0.0) & (dx <= CIRCLE_INNER_R_YD) & (dx * dx + dy * dy <= CIRCLE_INNER_R_YD ** 2)


def _frame_index(fr: dict, i: int) -> int:
    return int(fr.get("win_frame", fr.get("frame", i)))


def project_tracks_to_pitch(tracks: dict, H_img_to_pitch_yd: np.ndarray) -> dict:
    """Return a copy of a track file with pitch_yd [X, Y] (yards) and pitch_xy_m (metres) on every box.

    The foot point is the middle of the bottom edge of the box. H_img_to_pitch_yd[t] maps frame-t
    pixels to pitch yards (for example from track_clip_homographies).
    """
    Hs = np.asarray(H_img_to_pitch_yd, dtype=np.float64)
    if Hs.ndim == 2:
        Hs = Hs[None]
    out = dict(tracks)
    out["frames"] = []
    for i, fr in enumerate(tracks["frames"]):
        H = Hs[min(_frame_index(fr, i), len(Hs) - 1)]
        new_fr = dict(fr)
        new_tracks = []
        boxes = fr.get("tracks", [])
        feet = np.array([[0.5 * (t["bbox"][0] + t["bbox"][2]), t["bbox"][3]] for t in boxes],
                        dtype=np.float64).reshape(-1, 2)
        pts = project_pts(H, feet) if len(boxes) else feet
        for t, (x_yd, y_yd) in zip(boxes, pts):
            nt = dict(t)
            nt["pitch_yd"] = [round(float(x_yd), 3), round(float(y_yd), 3)]
            nt["pitch_xy_m"] = [round(float(x_yd * YD_TO_M), 3), round(float(y_yd * YD_TO_M), 3)]
            new_tracks.append(nt)
        new_fr["tracks"] = new_tracks
        out["frames"].append(new_fr)
    return out


def filter_off_pitch_tracks(
    tracks: dict,
    H_img_to_pitch_yd: Optional[np.ndarray] = None,
    margin_yd: float = 1.5,
) -> Tuple[dict, dict]:
    """Drop boxes whose foot point lies outside the 100 x 60 yd pitch polygon plus margin_yd.

    Boxes are projected with H_img_to_pitch_yd unless they already carry pitch_yd. The margin keeps
    players taking sideline hit-ins and corner hits. Returns (filtered tracks, summary).
    """
    if H_img_to_pitch_yd is not None:
        tracks = project_tracks_to_pitch(tracks, H_img_to_pitch_yd)
    out = dict(tracks)
    out["frames"] = []
    total = kept_n = 0
    dropped_by_region: Dict[str, int] = {}
    for fr in tracks["frames"]:
        kept = []
        for t in fr.get("tracks", []):
            if "pitch_yd" not in t:
                raise ValueError("boxes need pitch_yd; pass H_img_to_pitch_yd to project them first")
            total += 1
            x_yd, y_yd = t["pitch_yd"]
            if bool(in_pitch_polygon([[x_yd, y_yd]], margin_yd)[0]):
                kept.append(t)
                kept_n += 1
                continue
            if y_yd > FH_Y_MAX_YD + margin_yd:
                region = "beyond_far_sideline"
            elif y_yd < FH_Y_MIN_YD - margin_yd:
                region = "beyond_near_sideline"
            elif x_yd < FH_X_MIN_YD - margin_yd:
                region = "behind_left_goal"
            else:
                region = "behind_right_goal"
            dropped_by_region[region] = dropped_by_region.get(region, 0) + 1
        new_fr = dict(fr)
        new_fr["tracks"] = kept
        out["frames"].append(new_fr)
    summary = {
        "margin_yd": margin_yd,
        "boxes_before": total,
        "boxes_after": kept_n,
        "boxes_removed": total - kept_n,
        "dropped_by_region": dropped_by_region,
    }
    return out, summary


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
    wl = sub.add_parser("white_lines", help="per-frame image-to-pitch homography from painted white lines")
    wl.add_argument("--video", required=True)
    wl.add_argument("--anchor_yard", type=float, required=True,
                    help="yard number (0, 5, ..., 100) of one visible 5-yard line near --anchor_uv")
    wl.add_argument("--anchor_uv", required=True, help="u,v pixel on or near that yard line")
    wl.add_argument("--reanchor_interval", type=int, default=15)
    wl.add_argument("--out", required=True, help="output .npz with H_img_to_pitch_yd and H_img_to_pitch_m")
    fo = sub.add_parser("filter_off_pitch", help="project tracks to pitch yards and drop off-pitch boxes")
    fo.add_argument("--tracks", required=True)
    fo.add_argument("--homography", required=True, help=".npz from the white_lines subcommand")
    fo.add_argument("--margin_yd", type=float, default=1.5)
    fo.add_argument("--out", required=True)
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
    elif a.cmd == "white_lines":
        u, v = [float(s) for s in a.anchor_uv.split(",")]
        r = track_clip_homographies(a.video, a.anchor_yard, u, v, reanchor_interval=a.reanchor_interval)
        np.savez_compressed(a.out, H_img_to_pitch_yd=r["H_img_to_pitch_yd"],
                            H_img_to_pitch_m=r["H_img_to_pitch_m"], fps=r["fps"])
        meds = [s["median_px"] for s in r["keyframe_stats"].values() if s.get("median_px", 999) < 10]
        print(f"{a.out}: {r['n_frames']} frames, {len(r['keyframe_stats'])} keyframes anchored to white lines, "
              f"keyframe median error {np.median(meds) if meds else float('nan'):.2f} px, "
              f"{r['total_s']:.1f}s (p50 {r['p50_ms']:.1f} ms, p95 {r['p95_ms']:.1f} ms per frame)")
    elif a.cmd == "filter_off_pitch":
        Hs = np.load(a.homography)["H_img_to_pitch_yd"]
        T = json.load(open(a.tracks))
        t0 = time.perf_counter()
        out, summary = filter_off_pitch_tracks(T, Hs, a.margin_yd)
        summary["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        json.dump(out, open(a.out, "w"))
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
