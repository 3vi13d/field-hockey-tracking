#!/usr/bin/env python3
"""Recheck jump-split cuts with camera motion summed across the full window span.

The original jump test compares the median foot point of up to 5 observations
before a cut with the median of up to 5 after it, but subtracts camera motion
only between the two frames either side of the cut. When the windows sit several
frames away from the cut, or reach across a detection gap, uncompensated camera
pan is counted as player movement.

This stage recomputes that displacement with camera motion summed between the
median frame of the left window and the median frame of the right window, using
the unchanged jump allowance. A cut whose compensated displacement is within the
allowance is treated as a camera-pan artifact. The two pieces either side of the
cut are rejoined for naming when together they carry exactly one name. Existing
labels are never changed. A name is not drawn on a frame where it is already
drawn on another box, and not on boxes below the 0.30 detection confidence used
by scoring. A cut that coincides with a number or appearance cut is not rejoined.

python src/camera_pan.py --tracks tracks.json --state identity.json --out identity_pan.json
"""
from __future__ import annotations

import argparse

import safe_output
import json
from collections import defaultdict

import numpy as np

from split_tracks import (
    FPS,
    HEIGHT_M,
    JUMP_MARGIN_M,
    JUMP_SPEED,
    JUMP_WINDOW,
    collect_observations,
    estimate_scene_motion,
    label_of,
)

CONF_MIN = 0.30


def _median(vals):
    return float(np.median(vals))


def camera_shift_between(scene, frame_from, frame_to):
    shift = np.zeros(2)
    lo, hi = sorted((int(frame_from), int(frame_to)))
    for f in range(lo + 1, hi + 1):
        if f in scene:
            shift = shift + np.asarray(scene[f], dtype=float)
    return shift


def recheck_jump_cut(cut, frames, feet, heights, scene, fps=FPS):
    """Return compensated displacement for one jump cut, without relaxing thresholds."""
    b = cut["frame"]
    a = cut["after"]
    if b not in frames:
        return None
    i = frames.index(b)
    left = [f for f in frames[max(0, i - JUMP_WINDOW):i] if a - f <= 15]
    right = [f for f in frames[i:i + JUMP_WINDOW] if f - b <= 15]
    if len(left) < 3 or len(right) < 3:
        return None
    h = _median([heights[f] for f in left + right])
    if h < 8:
        return None
    ml = np.array([_median([feet[f][0] for f in left]), _median([feet[f][1] for f in left])])
    mr = np.array([_median([feet[f][0] for f in right]), _median([feet[f][1] for f in right])])
    fl = int(round(_median(left)))
    fr = int(round(_median(right)))
    shift = camera_shift_between(scene, fl, fr)
    dm = float(np.linalg.norm((mr - ml) - shift)) / h * HEIGHT_M
    allow = JUMP_SPEED * ((b - a) / fps) + JUMP_MARGIN_M
    return dict(
        cut=b,
        after=a,
        dm_original=cut.get("displacement_m"),
        dm_compensated=round(dm, 3),
        allow=round(allow, 3),
        left_median_frame=fl,
        right_median_frame=fr,
        camera_shift_px=[round(float(shift[0]), 1), round(float(shift[1]), 1)],
        pan_artifact=bool(dm <= allow),
    )


def build_pan_cache(tracks, split_log, team="A", fps=FPS):
    obs, allt, conf_at = collect_observations(tracks, team=team)
    scene = estimate_scene_motion(allt)
    out = []
    for row in split_log or []:
        tid = row["tid"]
        rows = sorted(obs.get(tid) or [])
        frames = [r[0] for r in rows]
        feet = {r[0]: ((r[1][0] + r[1][2]) / 2.0, r[1][3]) for r in rows}
        heights = {r[0]: r[1][3] - r[1][1] for r in rows}
        for c in row.get("cuts") or []:
            if c.get("reason") != "jump":
                continue
            rec = recheck_jump_cut(c, frames, feet, heights, scene, fps=fps)
            if rec is None:
                continue
            other = [x["reason"] for x in row["cuts"]
                     if x is not c and x.get("reason") not in ("jump",) and rec["after"] <= x["frame"] <= rec["cut"]]
            rec.update(tid=tid, other_cuts_between=other)
            out.append(rec)
    return dict(cuts=out, conf=conf_at, scene=scene)


def rejoin_pan_cuts(pieces, drawn, pan_cache, conf_min=CONF_MIN):
    drawn = dict(drawn)
    by_end = {}
    by_start = {}
    for i, p in enumerate(pieces):
        by_end[(p["tid"], p["end"])] = i
        by_start[(p["tid"], p["start"])] = i

    by_frame = defaultdict(set)
    for (fi, tid), v in drawn.items():
        lab = label_of(v)
        if lab is not None:
            by_frame[fi].add(lab)

    conf = pan_cache.get("conf") or {}
    log = []
    for c in pan_cache.get("cuts") or []:
        if not c.get("pan_artifact"):
            continue
        tid = c["tid"]
        ib = by_end.get((tid, c["after"]))
        ia = by_start.get((tid, c["cut"]))
        if ib is None or ia is None:
            continue
        if c.get("other_cuts_between"):
            log.append(dict(tid=tid, cut=c["cut"], skipped="number/appearance cut between"))
            continue
        pb, pa = pieces[ib], pieces[ia]
        names = set()
        for p in (pb, pa):
            for fi in p["frames"]:
                lab = label_of(drawn.get((fi, tid)))
                if lab is not None:
                    names.add(lab)
        if len(names) != 1:
            continue
        num = names.pop()
        n = 0
        clash = 0
        for p in (pb, pa):
            for fi in p["frames"]:
                k = (fi, tid)
                if label_of(drawn.get(k)) is not None:
                    continue
                cf = conf.get(k)
                if cf is None:
                    cf = conf.get(f"{k[0]}:{k[1]}")
                if cf is None or float(cf) < conf_min:
                    continue
                if num in by_frame[fi]:
                    clash += 1
                    continue
                drawn[k] = (num, "pan_compensated_rejoin")
                by_frame[fi].add(num)
                n += 1
        log.append(dict(tid=tid, cut=c["cut"], num=num, frames_named=n, skipped_clash=clash,
                        before=[pb["start"], pb["end"]], after=[pa["start"], pa["end"]],
                        dm_original=c.get("dm_original"), dm_compensated=c.get("dm_compensated"),
                        allow=c.get("allow")))
    return drawn, log


def apply_camera_pan(state, tracks, team="A", fps=FPS):
    cache = build_pan_cache(tracks, state.get("split_log"), team=team, fps=fps)
    drawn, log = rejoin_pan_cuts(state["pieces"], state["drawn"], cache)
    out = dict(state)
    out["drawn"] = drawn
    out["pan_cache"] = cache
    out["pan_log"] = log
    out["pan_applied"] = [x for x in log if x.get("frames_named")]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing an existing --out file; the old file is backed up first")
    a = ap.parse_args()
    safe_output.check_write(a.out, a.overwrite)
    tracks = json.load(open(a.tracks))
    doc = json.load(open(a.state))
    drawn = {}
    for k, v in (doc.get("drawn") or {}).items():
        fi, tid = k.split(":")
        drawn[(int(fi), int(tid))] = (str(v[0]), v[1] if isinstance(v, list) and len(v) > 1 else None)
    state = dict(pieces=doc["pieces"], drawn=drawn, split_log=doc.get("split_log") or [],
                 names=doc.get("names") or {})
    result = apply_camera_pan(state, tracks)
    payload = dict(
        drawn={f"{fi}:{tid}": [label_of(v), v[1] if isinstance(v, tuple) else None]
               for (fi, tid), v in result["drawn"].items()},
        applied=result["pan_applied"],
        cuts=result["pan_cache"]["cuts"],
    )
    json.dump(payload, safe_output.guarded_open(a.out, "w", a.overwrite), indent=1)
    print(json.dumps(dict(applied=len(result["pan_applied"]), jump_cuts=len(result["pan_cache"]["cuts"]))))


if __name__ == "__main__":
    main()
