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

Optional steps (off unless enabled):
  0. Static persistence filter (--persist): before the steps above, drop detections that sit still, which is how a
     broadcast scoreboard graphic shows up. Detections are linked into chains: a detection joins the chain of an
     earlier detection within --persist_link samples (default 2) if it is within --persist_px px (default 2) of that
     chain's anchor position. A chain whose detections span at least --persist_frames frames (default 10) and hold at
     least --persist_min_dets detections (default 3) is dropped.
     Linking across short misses lets the filter catch a graphic that flickers. A stationary ball at a dead-ball
     restart (penalty corner, free hit) is also still, so turn the filter off for those passages or use a polygon.
     --exclude_poly JSON drops every detection inside fixed image polygons, for example
     {"polygons": [[[0, 350], [130, 350], [130, 420], [0, 420]]]} (a bare list of polygons is also accepted).
  2b. Carrier-coupled interpolation (--carrier_tracks): for a gap of at most --carrier_max_gap frames (default 5),
     if the ball is within --carrier_radius box heights (default 0.6) of the feet of the same player track on the
     detections bounding the gap, the ball is treated as carried. The linear interpolation is blended (weight
     --carrier_blend, default 1.0) toward the carrier's foot position plus the ball-to-foot offset, linearly
     interpolated between the two bounding frames, so the ball follows the dribbler instead of cutting a straight
     line. --carrier_tracks is the stitched player track JSON
     ({"frames": [{"win_frame", "tracks": [{"track_id", "bbox"}]}]}).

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


def load_polygons(path):
    d = json.load(open(path))
    polys = d.get("polygons", []) if isinstance(d, dict) else d
    return [np.asarray(p, dtype=float) for p in polys]


def _inside(poly, x, y):
    """Ray-casting point-in-polygon test."""
    inside = False
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def drop_in_polygons(track, polygons):
    """Drop detections inside any polygon. Returns (track, dropped_frames)."""
    out, dropped = dict(track), []
    for f, v in track.items():
        if v is not None and any(_inside(p, v[0], v[1]) for p in polygons):
            out[f] = None
            dropped.append(f)
    return out, sorted(dropped)


def persistence_filter(track, persist_px=2.0, persist_frames=10, persist_link=2, persist_min_dets=3, frames=None):
    """Drop chains of near-stationary detections spanning >= persist_frames frames and holding at least
    persist_min_dets detections. Returns (track, dropped)."""
    frames = sorted(track) if frames is None else sorted(frames)
    step = frames[1] - frames[0] if len(frames) > 1 else 1
    det = [f for f in frames if track.get(f) is not None]
    chains = []  # each: {"anchor": (x, y), "members": [frames]}
    for f in det:
        x, y = track[f][0], track[f][1]
        best = None
        for c in chains:
            last = c["members"][-1]
            if 0 < (f - last) <= persist_link * step:
                d = float(np.hypot(x - c["anchor"][0], y - c["anchor"][1]))
                if d < persist_px and (best is None or d < best[0]):
                    best = (d, c)
        if best is None:
            chains.append({"anchor": (x, y), "members": [f]})
        else:
            best[1]["members"].append(f)
    out, dropped = dict(track), []
    for c in chains:
        m = c["members"]
        if len(m) >= max(2, persist_min_dets) and (m[-1] - m[0]) + step >= persist_frames:
            for f in m:
                out[f] = None
            dropped.extend(m)
    return out, sorted(dropped)


def load_feet(path):
    """Player tracks -> {frame: {track_id: (foot_x, foot_y, box_height)}}."""
    d = json.load(open(path))
    out = {}
    for fr in d["frames"]:
        m = {}
        for p in fr["tracks"]:
            x1, y1, x2, y2 = p["bbox"]
            m[p["track_id"]] = ((x1 + x2) / 2.0, float(y2), max(float(y2 - y1), 1.0))
        out[int(fr["win_frame"])] = m
    return out


def _carrier(ball, feet_f, radius):
    best = None
    for tid, (fx, fy, bh) in (feet_f or {}).items():
        d = float(np.hypot(ball[0] - fx, ball[1] - fy) / bh)
        if d <= radius and (best is None or d < best[0]):
            best = (d, tid)
    return None if best is None else best[1]


def _foot_at(feet, tid, f, a, b):
    if tid in feet.get(f, {}):
        return feet[f][tid][:2]
    fa, fb = feet.get(a, {}).get(tid), feet.get(b, {}).get(tid)
    if fa is None or fb is None:
        return None
    t = (f - a) / (b - a)
    return (fa[0] + t * (fb[0] - fa[0]), fa[1] + t * (fb[1] - fa[1]))


def carrier_coupled(track, linear_filled, feet, max_gap=5, radius=0.6, blend=1.0, frames=None):
    """Re-place linearly filled gap frames when the same player carries the ball on both sides of the gap.
    Returns (track, carrier_frames)."""
    frames = sorted(track) if frames is None else sorted(frames)
    step = frames[1] - frames[0] if len(frames) > 1 else 1
    filled = set(linear_filled)
    out = dict(track)
    coupled = []
    det = [f for f in frames if track.get(f) is not None and f not in filled]
    for a, b in zip(det, det[1:]):
        gap_frames = list(range(a + step, b, step))
        if not gap_frames or not all(f in filled for f in gap_frames):
            continue
        if (b - a) - step > max_gap:  # gap length in frames
            continue
        pa, pb = track[a], track[b]
        ca = _carrier(pa, feet.get(a), radius)
        if ca is None or ca != _carrier(pb, feet.get(b), radius):
            continue
        fa, fb = feet[a][ca], feet[b][ca]
        off_a = (pa[0] - fa[0], pa[1] - fa[1])
        off_b = (pb[0] - fb[0], pb[1] - fb[1])
        done = []
        for f in gap_frames:
            foot = _foot_at(feet, ca, f, a, b)
            if foot is None:
                done = None
                break
            t = (f - a) / (b - a)
            cx = foot[0] + off_a[0] + t * (off_b[0] - off_a[0])
            cy = foot[1] + off_a[1] + t * (off_b[1] - off_a[1])
            lx, ly, lc = track[f]
            done.append((f, ((1 - blend) * lx + blend * cx, (1 - blend) * ly + blend * cy, lc)))
        if done:
            for f, v in done:
                out[f] = v
                coupled.append(f)
    return out, coupled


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
    ap.add_argument("--persist", action="store_true", help="drop near-stationary detection chains (scoreboard)")
    ap.add_argument("--persist_px", type=float, default=2.0, help="max movement (px) from the chain anchor")
    ap.add_argument("--persist_frames", type=int, default=10, help="min span (frames) of a chain to drop it")
    ap.add_argument("--persist_link", type=int, default=2, help="max gap (samples) allowed inside a chain")
    ap.add_argument("--persist_min_dets", type=int, default=3,
                    help="min detections in a chain to drop it (stops two 5 fps samples 6 frames apart counting)")
    ap.add_argument("--exclude_poly", default=None, help="JSON file of static exclusion polygons")
    ap.add_argument("--carrier_tracks", default=None, help="player tracks JSON; enables carrier-coupled interpolation")
    ap.add_argument("--carrier_max_gap", type=int, default=5, help="longest gap (frames) for carrier coupling")
    ap.add_argument("--carrier_radius", type=float, default=0.6, help="ball-to-feet distance (box heights) to count as carried")
    ap.add_argument("--carrier_blend", type=float, default=1.0, help="0 = straight line, 1 = fully carrier-coupled")
    a = ap.parse_args()

    track, _ = load_ball(a.inp, a.conf, a.n_frames)
    params = dict(spike=not a.no_spike, spike_dev=a.spike_dev, spike_win=a.spike_win, replace=a.spike_replace,
                  max_gap=a.max_gap, max_speed=a.max_speed, min_anchor_conf=a.min_anchor_conf)
    pre, poly_dropped, persist_dropped = dict(track), [], []
    if a.exclude_poly:
        pre, poly_dropped = drop_in_polygons(pre, load_polygons(a.exclude_poly))
    if a.persist:
        pre, persist_dropped = persistence_filter(pre, a.persist_px, a.persist_frames, a.persist_link)
    out, removed, filled = postprocess(pre, frames=sorted(track), **params)
    coupled = []
    if a.carrier_tracks:
        feet = load_feet(a.carrier_tracks)
        out, coupled = carrier_coupled(out, filled, feet, a.carrier_max_gap, a.carrier_radius, a.carrier_blend)
    params.update(persist=a.persist, persist_px=a.persist_px, persist_frames=a.persist_frames,
                  persist_link=a.persist_link,
                  persist_min_dets=a.persist_min_dets, exclude_poly=bool(a.exclude_poly),
                  polygon_dropped=poly_dropped, persistence_dropped=persist_dropped,
                  carrier=bool(a.carrier_tracks), carrier_max_gap=a.carrier_max_gap,
                  carrier_radius=a.carrier_radius, carrier_blend=a.carrier_blend, carrier_coupled=coupled)
    save_ball(a.out, out, params, removed, filled)
    n_in = sum(v is not None for v in track.values())
    n_out = sum(v is not None for v in out.values())
    print(f"{a.inp}: {n_in}/{len(track)} frames with ball -> {n_out}/{len(out)} "
          f"(polygon dropped {len(poly_dropped)}, persistence dropped {len(persist_dropped)}, "
          f"spikes removed {len(removed)}, interpolated {len(filled)}, carrier-coupled {len(coupled)})")


if __name__ == "__main__":
    main()
