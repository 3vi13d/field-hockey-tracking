#!/usr/bin/env python3
"""Tag ball possession, passes, receptions and turnovers from a ball track and team-labelled player tracks.

Inputs:
  --ball    ball track JSON in the layout written by ball_postprocess.py ({"frames": [{"frame", "ball", "conf"}]})
  --tracks  stitched player tracks JSON ({"frames": [{"win_frame", "tracks": [{"track_id", "bbox", "team"}]}]})

Method:
  1. Frame possession. On each frame with a ball, every player is a candidate if the ball is within
     --radius box heights of the player's control point (the middle of the bottom edge of the box, the feet)
     and not above --upper_frac of the box height from the top (a ball in the air over a player is not theirs).
     Distances are divided by the player's box height so the radius scales with perspective. The nearest
     candidate takes the frame. Players labelled "other" (officials and goalkeepers) are ignored unless
     --keep_other is set; with it, a frame they win is labelled "other".
  2. Possession segments. The frame labels are smoothed with a majority vote over --smooth frames. Runs of the
     same player shorter than --min_dwell frames are dropped. Consecutive runs of the same player separated by
     at most --bridge frames without another possessor are merged (short detection gaps while dribbling).
  3. Events. Each pair of consecutive possession segments A -> B is an event if the gap between them is at most
     --max_gap frames and the two players differ. Same team: "pass" (the second segment is the reception).
     Different teams: "turnover". If either side is "other": "other_touch".
     start_frame is the last frame of A, end_frame the first frame of B, duration_s the time between them,
     distance_bh the distance between the ball at start_frame and at end_frame divided by the mean box height
     of the two players.

Output: JSON with "params", "possessions" (segments) and "events".
"""
import argparse
import json

import numpy as np


def load_ball(path):
    d = json.load(open(path))
    out = {}
    for r in d["frames"]:
        b = r.get("ball")
        out[int(r["frame"])] = (float(b[0]), float(b[1])) if b is not None else None
    return out


def load_tracks(path):
    d = json.load(open(path))
    return {int(fr["win_frame"]): fr["tracks"] for fr in d["frames"]}


def candidates(ball, players, radius, upper_frac, keep_other):
    """Players that could control the ball on this frame: [(dist_bh, track_id, team)], nearest first."""
    out = []
    for p in players:
        team = p.get("team")
        if team == "other" and not keep_other:
            continue
        x1, y1, x2, y2 = p["bbox"]
        bh = max(y2 - y1, 1.0)
        if ball[1] < y1 + upper_frac * bh:
            continue
        d = float(np.hypot(ball[0] - (x1 + x2) / 2, ball[1] - y2) / bh)
        if d <= radius:
            out.append((d, p["track_id"], team))
    return sorted(out)


def assign_owners(frames, ball, tracks, radius, upper_frac, keep_other, margin):
    """Frame owners with hysteresis: the previous owner keeps the ball while within the radius unless another
    player is closer by more than 'margin' box heights."""
    owners, prev = [], None
    for f in frames:
        if ball[f] is None:
            owners.append(None)
            continue
        c = candidates(ball[f], tracks[f], radius, upper_frac, keep_other)
        if not c:
            owners.append(None)
            continue
        pick = c[0]
        if prev is not None and pick[1] != prev:
            pc = [x for x in c if x[1] == prev]
            if pc and pc[0][0] - pick[0] <= margin:
                pick = pc[0]
        owners.append(pick[1])
        prev = pick[1]
    return owners


def smooth(labels, win):
    """Majority vote over a centred window of 'win' frames (None counts as a label)."""
    if win <= 1:
        return list(labels)
    h = win // 2
    out = []
    for i in range(len(labels)):
        counts = {}
        for j in range(max(0, i - h), min(len(labels), i + h + 1)):
            counts[labels[j]] = counts.get(labels[j], 0) + 1
        top = max(counts.values())
        cands = [k for k, v in counts.items() if v == top]
        out.append(labels[i] if labels[i] in cands else cands[0])
    return out


def segments(frames, labels, min_dwell, bridge):
    """Runs of one possessor. Returns list of dicts with track_id, start, end."""
    runs = []
    for f, lab in zip(frames, labels):
        if lab is None:
            continue
        if runs and runs[-1]["track_id"] == lab and f - runs[-1]["end"] - 1 <= bridge:
            runs[-1]["end"] = f
        else:
            runs.append({"track_id": lab, "start": f, "end": f})
    # a short run of another player inside one player's possession should not split it
    merged = []
    for r in runs:
        if (len(merged) >= 2 and merged[-2]["track_id"] == r["track_id"]
                and merged[-1]["end"] - merged[-1]["start"] + 1 < min_dwell
                and r["start"] - merged[-2]["end"] - 1 <= bridge):
            merged.pop()
            merged[-1]["end"] = r["end"]
        else:
            merged.append(dict(r))
    return [r for r in merged if r["end"] - r["start"] + 1 >= min_dwell]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def build(ball, tracks, radius=0.6, upper_frac=0.5, keep_other=False, smooth_win=3, min_dwell=4, bridge=6,
          max_gap=45, fps=30000 / 1001, margin=0.15, min_dist=0.0, max_overlap=1.0):
    frames = sorted(set(ball) & set(tracks))
    owners, teams, boxes = [], {}, {}
    for f in frames:
        for p in tracks[f]:
            boxes[(f, p["track_id"])] = p["bbox"]
            teams[p["track_id"]] = p.get("team")
    owners = assign_owners(frames, ball, tracks, radius, upper_frac, keep_other, margin)
    owners = smooth(owners, smooth_win)
    segs = segments(frames, owners, min_dwell, bridge)
    for s in segs:
        s["team"] = teams.get(s["track_id"])
        s["duration_s"] = round((s["end"] - s["start"] + 1) / fps, 3)

    def bh(f, tid):
        b = boxes.get((f, tid))
        return (b[3] - b[1]) if b else None

    events = []
    for a, b in zip(segs, segs[1:]):
        gap = b["start"] - a["end"]
        if a["track_id"] == b["track_id"] or gap > max_gap:
            continue
        if a["team"] == "other" or b["team"] == "other":
            et = "other_touch"
        elif a["team"] == b["team"]:
            et = "pass"
        else:
            et = "turnover"
        pa, pb = ball.get(a["end"]), ball.get(b["start"])
        hs = [h for h in (bh(a["end"], a["track_id"]), bh(b["start"], b["track_id"])) if h]
        dist = None
        if pa is not None and pb is not None and hs:
            dist = round(float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]) / np.mean(hs)), 2)
        # a transfer between two players whose boxes overlap is a duel or a duplicated box, not a pass
        ov = 0.0
        for f in (a["end"], b["start"]):
            bf, bt = boxes.get((f, a["track_id"])), boxes.get((f, b["track_id"]))
            if bf and bt:
                ov = max(ov, iou(bf, bt))
        if ov > max_overlap:
            continue
        if dist is not None and dist < min_dist:
            continue
        events.append({"event_type": et, "start_frame": a["end"], "end_frame": b["start"],
                       "duration_s": round((b["start"] - a["end"]) / fps, 3),
                       "from_track_id": a["track_id"], "to_track_id": b["track_id"],
                       "from_team": a["team"], "to_team": b["team"], "distance_bh": dist})
    return segs, events


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ball", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--radius", type=float, default=0.6, help="possession radius in box heights around the feet")
    ap.add_argument("--upper_frac", type=float, default=0.5, help="ignore the ball if above this fraction of the box")
    ap.add_argument("--keep_other", action="store_true", help="let REF/GK (team 'other') take possession")
    ap.add_argument("--smooth", type=int, default=3, help="majority-vote window (frames) on frame possession")
    ap.add_argument("--min_dwell", type=int, default=4, help="min frames of possession to count")
    ap.add_argument("--bridge", type=int, default=6, help="max gap (frames) bridged within one player's possession")
    ap.add_argument("--max_gap", type=int, default=45, help="max frames between release and reception")
    ap.add_argument("--margin", type=float, default=0.15,
                    help="hysteresis: the previous owner keeps the ball unless another player is closer by this (box heights)")
    ap.add_argument("--min_dist", type=float, default=0.0, help="drop events whose ball travel is below this (box heights)")
    ap.add_argument("--max_overlap", type=float, default=1.0,
                    help="drop events where the two players' boxes overlap more than this IoU at release or reception")
    ap.add_argument("--fps", type=float, default=30000 / 1001)
    a = ap.parse_args()
    params = dict(radius=a.radius, upper_frac=a.upper_frac, keep_other=a.keep_other, smooth=a.smooth,
                  min_dwell=a.min_dwell, bridge=a.bridge, max_gap=a.max_gap, margin=a.margin, min_dist=a.min_dist,
                  max_overlap=a.max_overlap, fps=a.fps)
    segs, events = build(load_ball(a.ball), load_tracks(a.tracks), a.radius, a.upper_frac, a.keep_other, a.smooth,
                         a.min_dwell, a.bridge, a.max_gap, a.fps, a.margin, a.min_dist, a.max_overlap)
    json.dump({"params": params, "possessions": segs, "events": events}, open(a.out, "w"), indent=1)
    counts = {}
    for e in events:
        counts[e["event_type"]] = counts.get(e["event_type"], 0) + 1
    print(f"{a.out}: {len(segs)} possessions, {len(events)} events {counts}")
    for e in events:
        print(f"  {e['event_type']:11s} {e['start_frame']:4d}->{e['end_frame']:4d} "
              f"id{e['from_track_id']}({e['from_team']}) -> id{e['to_track_id']}({e['to_team']}) d={e['distance_bh']}")


if __name__ == "__main__":
    main()
