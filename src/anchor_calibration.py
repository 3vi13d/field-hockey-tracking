#!/usr/bin/env python3
"""Optional manual one-frame landmark calibration and projection to pitch metres.

For automatic per-frame pitch coordinates from the painted white lines, use
`python src/pitch_homography.py white_lines` instead.

Automatic detection of painted field lines is unreliable on faint multi-use turf, so metric
coordinates come from a single anchor frame instead: pick 4 or more known pitch landmarks on one
clear frame (for example intersections of yard lines and hash rows on a multi-use field, or the
corners of the hockey centre area), give each its pitch coordinate in metres, and save the result as
a venue preset JSON. The preset holds H_ref, the mapping from anchor-frame pixels to pitch metres.
Combined with the per-frame camera homographies from pitch_homography.py (G[t] maps frame t to
frame 0), every player or ball position in the clip is projected to pitch metres. Projection is a
few matrix products per clip, so it adds no measurable runtime.

Modes
  click    Interactive OpenCV window on one anchor frame. Left-click a landmark, then type its pitch
           coordinate in the terminal (or predefine landmarks with --landmarks). Keys: u = undo,
           r = reset, s = save preset, q = quit without saving.
  fit      Headless. Build a preset from --points or from an existing --anchor_json (servers, CI).
  project  Headless. Project tracks to pitch metres with a preset and a motion .npz.
  check    Headless. Summarise projected coordinates (range, share inside the pitch with margin).

Examples
  python src/anchor_calibration.py click --video clip.mp4 --anchor_frame 0 --out configs/venue.json
  python src/anchor_calibration.py fit --anchor_json configs/venue.json --out outputs/venue_H.json
  python src/anchor_calibration.py fit --points "1428.1,861.1,0,0; 651.3,583.3,18.288,16.256; ..." --out venue.json
  python src/anchor_calibration.py project --anchor_json configs/venue.json --motion motion.npz \
      --tracks tracks_stitched.json --out tracks_pitch.json
  python src/anchor_calibration.py check --tracks tracks_pitch.json

Preset JSON
  {"venue": str, "anchor_frame": int, "image_size": [w, h], "pitch_size_m": [length, width],
   "pitch_origin": str, "points": [{"name": str, "image": [u, v], "pitch": [X_m, Y_m]}, ...],
   "H_ref": 3x3 list (anchor-frame pixels -> pitch metres), "rms_m": float}
  A preset is reusable for any clip from the same fixed camera only if its anchor frame is frame 0
  of that clip's motion file, or if --anchor_frame matches the frame used for the preset.
"""
import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pitch_homography import calibrate_reference, image_to_pitch, project_points  # noqa: E402
import safe_output

DEFAULT_PITCH = (91.4, 55.0)


# ---------------------------------------------------------------- preset I/O

def parse_points(text: str) -> List[dict]:
    """Parse "u,v,X,Y;u,v,X,Y;..." into point dicts."""
    pts = []
    for i, chunk in enumerate(p.strip() for p in text.split(";") if p.strip()):
        vals = [float(v) for v in chunk.split(",")]
        if len(vals) != 4:
            raise ValueError(f"point {i + 1}: expected u,v,X,Y but got {chunk!r}")
        pts.append({"name": f"p{i + 1}", "image": vals[:2], "pitch": vals[2:]})
    return pts


def fit_preset(points: List[dict], anchor_frame: int = 0, venue: str = "venue",
               image_size: Optional[List[int]] = None, pitch_size_m=DEFAULT_PITCH,
               pitch_origin: str = "") -> dict:
    if len(points) < 4:
        raise ValueError("at least 4 landmark correspondences are required")
    img = np.array([p["image"] for p in points], np.float64)
    if len(points) == 4 and abs(cv2.contourArea(cv2.convexHull(img.astype(np.float32)))) < 1.0:
        raise ValueError("the 4 image points are (nearly) collinear")
    H, rms = calibrate_reference(points)
    preset = {"venue": venue, "anchor_frame": int(anchor_frame)}
    if image_size:
        preset["image_size"] = [int(image_size[0]), int(image_size[1])]
    preset.update({"pitch_size_m": [float(pitch_size_m[0]), float(pitch_size_m[1])],
                   "pitch_origin": pitch_origin, "points": points,
                   "H_ref": np.asarray(H).tolist(), "rms_m": round(float(rms), 4),
                   "n_points": len(points)})
    return preset


def load_preset(path: str) -> dict:
    """Load a preset; recompute H_ref from its points if it is missing."""
    d = json.load(open(path))
    if "H_ref" not in d:
        d.update(fit_preset(d["points"], d.get("anchor_frame", 0), d.get("venue", "venue"),
                            d.get("image_size"), d.get("pitch_size_m", DEFAULT_PITCH),
                            d.get("pitch_origin", "")))
    return d


def save_preset(preset: dict, path: str) -> None:
    safe_output.cli_validate(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with safe_output.cli_open(path, "w") as f:
        json.dump(preset, f, indent=1)
    print(f"{path}: preset '{preset['venue']}', anchor frame {preset['anchor_frame']}, "
          f"{preset['n_points']} points, RMS {preset['rms_m']:.3f} m")


# ---------------------------------------------------------------- interactive click UI

def read_frame(video: str, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video {video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read frame {index} from {video}")
    return frame


def click_ui(frame: np.ndarray, landmarks: List[dict], scale: float = 1.0) -> Optional[List[dict]]:
    """Show the anchor frame and collect clicks. landmarks: optional [{"name", "pitch": [X, Y]}]."""
    clicks: List[List[float]] = []
    win = "anchor calibration: click landmarks | u undo | r reset | s save | q quit"
    view = cv2.resize(frame, None, fx=scale, fy=scale) if scale != 1.0 else frame.copy()

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and (not landmarks or len(clicks) < len(landmarks)):
            clicks.append([x / scale, y / scale])

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    try:
        while True:
            img = view.copy()
            for i, (u, v) in enumerate(clicks):
                p = (int(round(u * scale)), int(round(v * scale)))
                cv2.drawMarker(img, p, (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
                label = landmarks[i]["name"] if landmarks else str(i + 1)
                cv2.putText(img, label, (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if landmarks and len(clicks) < len(landmarks):
                nxt = landmarks[len(clicks)]
                msg = f"click {nxt['name']} at pitch {nxt['pitch']}"
            else:
                msg = f"{len(clicks)} points clicked"
            cv2.putText(img, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(win, img)
            k = cv2.waitKey(20) & 0xFF
            if k == ord("u") and clicks:
                clicks.pop()
            elif k == ord("r"):
                clicks.clear()
            elif k == ord("s"):
                if len(clicks) >= 4:
                    break
                print("need at least 4 points before saving")
            elif k in (ord("q"), 27):
                return None
    finally:
        cv2.destroyAllWindows()

    points = []
    for i, (u, v) in enumerate(clicks):
        if landmarks:
            lm = landmarks[i]
            points.append({"name": lm["name"], "image": [round(u, 1), round(v, 1)], "pitch": lm["pitch"]})
        else:
            while True:
                try:
                    xy = [float(s) for s in input(f"point {i + 1} at pixel ({u:.1f}, {v:.1f}), "
                                                  "enter pitch X_m,Y_m: ").split(",")]
                    if len(xy) == 2:
                        break
                except ValueError:
                    pass
                print("please enter two numbers separated by a comma")
            points.append({"name": f"p{i + 1}", "image": [round(u, 1), round(v, 1)], "pitch": xy})
    return points


# ---------------------------------------------------------------- projection

def project_tracks(preset: dict, motion: str, tracks: dict, anchor_frame: Optional[int] = None) -> dict:
    """Add pitch_xy_m to every player track (foot point) and ball (centre, if a 'ball' entry exists)."""
    G = np.load(motion)["G"]
    ref = preset.get("anchor_frame", 0) if anchor_frame is None else anchor_frame
    if not 0 <= ref < len(G):
        raise ValueError(f"anchor frame {ref} outside motion file with {len(G)} frames")
    M = image_to_pitch(G, np.asarray(preset["H_ref"], np.float64), ref)
    for i, fr in enumerate(tracks["frames"]):
        t = min(int(fr.get("win_frame", i)), len(M) - 1)
        for tr in fr.get("tracks", []):
            x1, y1, x2, y2 = tr["bbox"]
            X, Y = project_points([[(x1 + x2) / 2.0, y2]], M[t])[0]
            tr["pitch_xy_m"] = [round(float(X), 2), round(float(Y), 2)]
        ball = fr.get("ball")
        if isinstance(ball, dict) and "bbox" in ball:
            x1, y1, x2, y2 = ball["bbox"]
            X, Y = project_points([[(x1 + x2) / 2.0, (y1 + y2) / 2.0]], M[t])[0]
            ball["pitch_xy_m"] = [round(float(X), 2), round(float(Y), 2)]
        elif isinstance(ball, (list, tuple)) and len(ball) >= 2:
            X, Y = project_points([[ball[0], ball[1]]], M[t])[0]
            fr["ball_pitch_xy_m"] = [round(float(X), 2), round(float(Y), 2)]
    return tracks


def check_tracks(tracks: dict, pitch_size=DEFAULT_PITCH, margin: float = 5.0,
                 x_range: Optional[tuple] = None, y_range: Optional[tuple] = None) -> dict:
    """Summarise pitch_xy_m values. Bounds default to [0, length] x [0, width] unless given."""
    P = np.array([tr["pitch_xy_m"] for fr in tracks["frames"] for tr in fr.get("tracks", [])
                  if "pitch_xy_m" in tr], np.float64).reshape(-1, 2)
    xr = x_range or (0.0, pitch_size[0])
    yr = y_range or (0.0, pitch_size[1])
    inside = ((P[:, 0] >= xr[0] - margin) & (P[:, 0] <= xr[1] + margin) &
              (P[:, 1] >= yr[0] - margin) & (P[:, 1] <= yr[1] + margin)) if len(P) else np.zeros(0, bool)
    finite = np.isfinite(P).all(axis=1) if len(P) else np.zeros(0, bool)
    q = lambda a, p: round(float(np.percentile(a, p)), 2) if len(a) else None
    return {"n_points": int(len(P)), "n_finite": int(finite.sum()),
            "x_p1_p50_p99": [q(P[:, 0], 1), q(P[:, 0], 50), q(P[:, 0], 99)],
            "y_p1_p50_p99": [q(P[:, 1], 1), q(P[:, 1], 50), q(P[:, 1], 99)],
            "x_bounds": list(xr), "y_bounds": list(yr), "margin_m": margin,
            "inside_share": round(float(inside.mean()), 4) if len(P) else None}


# ---------------------------------------------------------------- CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("click", help="interactive 4-point click UI on one anchor frame")
    c.add_argument("--video", required=True)
    c.add_argument("--anchor_frame", type=int, default=0)
    c.add_argument("--landmarks", default=None,
                   help='optional JSON list [{"name": ..., "pitch": [X, Y]}, ...] in click order')
    c.add_argument("--scale", type=float, default=1.0, help="display scale for the window")
    c.add_argument("--venue", default="venue")
    c.add_argument("--pitch_size", default="91.4,55.0")
    c.add_argument("--pitch_origin", default="")
    c.add_argument("--out", required=True)

    f = sub.add_parser("fit", help="headless: build a preset from --points or --anchor_json")
    src = f.add_mutually_exclusive_group(required=True)
    src.add_argument("--points", help='"u,v,X,Y;u,v,X,Y;..." with pixels and pitch metres')
    src.add_argument("--anchor_json", help="JSON with points (and optional anchor_frame, venue, ...)")
    f.add_argument("--anchor_frame", type=int, default=None)
    f.add_argument("--venue", default=None)
    f.add_argument("--out", required=True)

    p = sub.add_parser("project", help="project tracks to pitch metres")
    p.add_argument("--anchor_json", required=True)
    p.add_argument("--motion", required=True, help="motion .npz from pitch_homography.py motion")
    p.add_argument("--tracks", required=True)
    p.add_argument("--anchor_frame", type=int, default=None,
                   help="frame index in the motion file that the preset was made on (default: preset)")
    p.add_argument("--out", required=True)

    k = sub.add_parser("check", help="summarise projected pitch coordinates")
    k.add_argument("--tracks", required=True)
    k.add_argument("--pitch_size", default="91.4,55.0")
    k.add_argument("--x_range", default=None, help="min,max pitch X of the pitch edges")
    k.add_argument("--y_range", default=None, help="min,max pitch Y of the pitch edges")
    k.add_argument("--margin", type=float, default=5.0)

    safe_output.add_cli_args(ap)
    a = ap.parse_args()
    safe_output.configure_cli(a, [getattr(a, 'out', None)])
    rng = lambda s: tuple(float(v) for v in s.split(",")) if s else None

    if a.cmd == "click":
        frame = read_frame(a.video, a.anchor_frame)
        landmarks = json.load(open(a.landmarks)) if a.landmarks else []
        pts = click_ui(frame, landmarks, a.scale)
        if pts is None:
            print("quit without saving")
            return
        save_preset(fit_preset(pts, a.anchor_frame, a.venue, [frame.shape[1], frame.shape[0]],
                               rng(a.pitch_size), a.pitch_origin), a.out)
    elif a.cmd == "fit":
        if a.points:
            pts, meta = parse_points(a.points), {}
        else:
            meta = json.load(open(a.anchor_json))
            pts = meta["points"]
        ref = a.anchor_frame if a.anchor_frame is not None else meta.get("anchor_frame", 0)
        save_preset(fit_preset(pts, ref, a.venue or meta.get("venue", "venue"), meta.get("image_size"),
                               meta.get("pitch_size_m", DEFAULT_PITCH), meta.get("pitch_origin", "")), a.out)
    elif a.cmd == "project":
        preset = load_preset(a.anchor_json)
        T = json.load(open(a.tracks))
        t0 = time.perf_counter()
        project_tracks(preset, a.motion, T, a.anchor_frame)
        ms = (time.perf_counter() - t0) * 1000.0
        json.dump(T, safe_output.cli_open(a.out, "w"))
        n = sum(len(fr.get("tracks", [])) for fr in T["frames"])
        print(f"{a.out}: projected {n} track boxes over {len(T['frames'])} frames in {ms:.1f} ms")
    elif a.cmd == "check":
        T = json.load(open(a.tracks))
        print(json.dumps(check_tracks(T, rng(a.pitch_size), a.margin, rng(a.x_range), rng(a.y_range))))


if __name__ == "__main__":
    main()
