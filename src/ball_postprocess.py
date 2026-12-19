#!/usr/bin/env python3
"""Post-process a per-frame ball track: reject 1-frame teleport spikes, then fill short gaps by linear interpolation.

Input (--inp), one of:
  * JSON {"frames": [{"frame": f, "ball": [x, y] | null, "conf": c | null}, ...]}  (static-filtered ball track)
  * JSON {"dets": [[frame, x, y, conf], ...]}  (raw or filtered detections; the highest-conf detection per frame
    with conf >= --conf is used)
  * .npy array of shape (N, 4) with rows [frame, x, y, conf] (same rule as "dets")
Frames may be any constant step apart (for example every 6th frame for 5 fps labels).

Steps:
  1. Spike rejection: a detection further than --spike_dev px from the straight line between its nearest detected
     neighbours on both sides (each within --spike_win samples) is a 1-frame teleport if the two neighbours are
     closer to each other than that deviation. It is removed (or replaced by the interpolated point with
     --spike_replace).
  2. Short-gap interpolation: a run of at most --max_gap missing samples bounded by detections on both sides is
     filled linearly if the implied speed is <= --max_speed px per frame and both bounding detections have
     conf >= --min_anchor_conf.

Output: JSON with the same "frames" layout as the first input format, plus "postprocess" (parameters and the
frames removed or filled).
"""
import argparse
import json

import numpy as np


def reject_spikes(track, spike_dev=60.0, spike_win=12, replace=False):
    """Remove 1-sample teleport spikes. track: {frame: (x, y, conf) or None}. Returns (track, removed_frames)."""
    det = sorted(f for f, v in track.items() if v is not None)
    out = dict(track)
    removed = []
    for i in range(1, len(det) - 1):
        a, f, b = det[i - 1], det[i], det[i + 1]
        if f - a > spike_win or b - f > spike_win:
            continue
        pa, p, pb = track[a], track[f], track[b]
        t = (f - a) / (b - a)
        ix, iy = pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])
        dev = np.hypot(p[0] - ix, p[1] - iy)
        if dev > spike_dev and np.hypot(pb[0] - pa[0], pb[1] - pa[1]) < dev:
            removed.append(f)
            out[f] = (ix, iy, min(pa[2], pb[2])) if replace else None
    return out, removed


def interpolate_gaps(track, max_gap=5, max_speed=30.0, min_anchor_conf=0.45, frames=None):
    """Fill short gaps linearly. Returns (track, filled_frames)."""
    frames = sorted(track) if frames is None else sorted(frames)
    out = {f: track.get(f) for f in frames}
    det = [f for f in frames if out[f] is not None]
    filled = []
    step = frames[1] - frames[0] if len(frames) > 1 else 1
    for a, b in zip(det, det[1:]):
        gap = (b - a) // step - 1
        if gap <= 0 or gap > max_gap:
            continue
        pa, pb = out[a], out[b]
        if np.hypot(pb[0] - pa[0], pb[1] - pa[1]) / (b - a) > max_speed:
            continue
        if min(pa[2], pb[2]) < min_anchor_conf:
            continue
        for f in range(a + step, b, step):
            t = (f - a) / (b - a)
            out[f] = (pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1]), float(min(pa[2], pb[2])))
            filled.append(f)
    return out, filled


def postprocess(track, spike=True, spike_dev=60.0, spike_win=12, replace=False, max_gap=5, max_speed=30.0,
                min_anchor_conf=0.45, frames=None):
    """Spike rejection followed by short-gap interpolation. Returns (track, removed_frames, filled_frames)."""
    t = dict(track)
    removed = []
    if spike:
        t, removed = reject_spikes(t, spike_dev, spike_win, replace)
    t, filled = interpolate_gaps(t, max_gap, max_speed, min_anchor_conf, frames)
    return t, removed, filled


def load_ball(path, conf=0.25, n_frames=None):
    """Load a ball track. Returns ({frame: (x, y, conf) or None}, meta dict)."""
    if path.endswith(".npy"):
        rows = np.load(path).reshape(-1, 4).tolist()
        data = {"dets": rows}
    else:
        data = json.load(open(path))
    if "frames" in data:
        track = {}
        for r in data["frames"]:
            b = r.get("ball")
            track[int(r["frame"])] = (float(b[0]), float(b[1]), float(r.get("conf") or 0.0)) if b is not None else None
        return track, data
    best = {}
    for f, x, y, c in data["dets"]:
        f = int(f)
        if c >= conf and (f not in best or c > best[f][2]):
            best[f] = (float(x), float(y), float(c))
    last = max([int(r[0]) for r in data["dets"]] + [-1])
    n = n_frames if n_frames else last + 1
    return {f: best.get(f) for f in range(n)}, data


def save_ball(path, track, params, removed, filled, extra=None):
    frames = [{"frame": f, "ball": [round(track[f][0], 2), round(track[f][1], 2)] if track[f] is not None else None,
               "conf": round(track[f][2], 4) if track[f] is not None else None,
               **({"interpolated": True} if f in set(filled) else {})} for f in sorted(track)]
    out = {"frames": frames, "postprocess": {**params, "spike_removed": removed, "interpolated": filled,
                                            "n_spike_removed": len(removed), "n_interpolated": len(filled)}}
    if extra:
        out.update(extra)
    json.dump(out, open(path, "w"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inp", required=True, help="ball track JSON or detections .npy")
    ap.add_argument("--out", required=True, help="output JSON")
    ap.add_argument("--conf", type=float, default=0.25, help="min confidence when the input is a detection list")
    ap.add_argument("--n_frames", type=int, default=None, help="clip length when the input is a detection list")
    ap.add_argument("--no_spike", action="store_true", help="skip spike rejection")
    ap.add_argument("--spike_dev", type=float, default=60.0, help="min deviation (px) from the neighbour line")
    ap.add_argument("--spike_win", type=int, default=12, help="max samples between a spike and each neighbour")
    ap.add_argument("--spike_replace", action="store_true", help="replace a spike by the interpolated point")
    ap.add_argument("--max_gap", type=int, default=5, help="longest gap (samples) to fill; 0 disables filling")
    ap.add_argument("--max_speed", type=float, default=30.0, help="max implied speed (px per frame) across a gap")
    ap.add_argument("--min_anchor_conf", type=float, default=0.45, help="min confidence of both bounding detections")
    a = ap.parse_args()

    track, _ = load_ball(a.inp, a.conf, a.n_frames)
    params = dict(spike=not a.no_spike, spike_dev=a.spike_dev, spike_win=a.spike_win, replace=a.spike_replace,
                  max_gap=a.max_gap, max_speed=a.max_speed, min_anchor_conf=a.min_anchor_conf)
    out, removed, filled = postprocess(track, frames=sorted(track), **params)
    save_ball(a.out, out, params, removed, filled)
    n_in = sum(v is not None for v in track.values())
    n_out = sum(v is not None for v in out.values())
    print(f"{a.inp}: {n_in}/{len(track)} frames with ball -> {n_out}/{len(out)} "
          f"(spikes removed {len(removed)}, interpolated {len(filled)})")


if __name__ == "__main__":
    main()
