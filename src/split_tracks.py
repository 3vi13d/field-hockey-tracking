#!/usr/bin/env python3
"""Split mixed-identity tracks and name pieces from clean two-digit jersey reads.

A track is cut when:
  - observations are separated by more than GAP_CAP frames
  - pan-compensated foot displacement exceeds the jump allowance
  - kit score shows a sustained team-colour change across APP_KIT_MID
  - two strong runs of different clean jersey numbers appear on the same track

A piece is named only when one two-digit number has enough weighted votes, those
reads span two separate moments, and no rival number has comparable clean support.

python src/split_tracks.py --tracks tracks.json --reads reads.json --kit kit.json \\
    --roster roster.json --out pieces.json
"""
from __future__ import annotations

import argparse

import safe_output
import json
import math
from collections import Counter, defaultdict

import numpy as np

GAP_CAP = 45
JUMP_SPEED = 9.0
JUMP_MARGIN_M = 2.0
JUMP_WINDOW = 5
HEIGHT_M = 1.70
APP_W = 15
APP_KIT_MID = 0.28
APP_KIT_DIFF = 0.50
CLEAN = 0.80
MOMENT = 15
FPS = 29.97002997002997
VOTE_MIN = 0.55


def gap_cuts(frames, cap=GAP_CAP):
    cuts = []
    for a, b in zip(frames, frames[1:]):
        if b - a > cap:
            cuts.append(dict(frame=b, reason="gap", gap=b - a, after=a))
    return cuts


def _median_small(vals):
    """Median of a short list, same result as numpy median (mean of the two middle values when even)."""
    s = sorted(vals)
    n = len(s)
    m = n // 2
    if n % 2:
        return float(s[m])
    return float((s[m - 1] + s[m]) / 2.0)


def jump_cuts(frames, feet_xy, heights, scene, fps=FPS):
    """feet_xy: frame -> (x, y) image foot. heights: frame -> box height. scene: frame -> median camera step."""
    raw = []
    n = len(frames)
    for i in range(1, n):
        a, b = frames[i - 1], frames[i]
        if b - a > GAP_CAP:
            continue
        left = [f for f in frames[max(0, i - JUMP_WINDOW):i] if a - f <= 15]
        right = [f for f in frames[i:i + JUMP_WINDOW] if f - b <= 15]
        if len(left) < 3 or len(right) < 3:
            continue
        mlx = _median_small([feet_xy[f][0] for f in left])
        mly = _median_small([feet_xy[f][1] for f in left])
        mrx = _median_small([feet_xy[f][0] for f in right])
        mry = _median_small([feet_xy[f][1] for f in right])
        h = _median_small([heights[f] for f in left + right])
        if h < 8:
            continue
        sx = 0.0
        sy = 0.0
        for f in range(a + 1, b + 1):
            step = scene.get(f)
            if step is not None:
                sx = sx + step[0]
                sy = sy + step[1]
        dx = (mrx - mlx) - sx
        dy = (mry - mly) - sy
        dm = math.sqrt(dx * dx + dy * dy) / h * HEIGHT_M
        allow = JUMP_SPEED * ((b - a) / fps) + JUMP_MARGIN_M
        if dm > allow:
            raw.append((dm - allow, b, dm, a))
    raw.sort(key=lambda r: r[1])
    kept = []
    for item in raw:
        if kept and item[1] - kept[-1][1] <= 15:
            if item[0] > kept[-1][0]:
                kept[-1] = item
        else:
            kept.append(item)
    return [dict(frame=b, reason="jump", displacement_m=round(dm, 2), after=a) for _, b, dm, a in kept]


def appearance_cuts(samples):
    """samples: sorted list of (frame, kit_score). Sustained team-colour change."""
    if len(samples) < 2 * APP_W:
        return []
    scores = np.array([s[1] for s in samples], float)
    fs = [s[0] for s in samples]
    raw = []
    for i in range(APP_W, len(samples) - APP_W + 1):
        a = _median_small(scores[i - APP_W:i].tolist())
        b = _median_small(scores[i:i + APP_W].tolist())
        if abs(a - b) >= APP_KIT_DIFF and ((a < APP_KIT_MID <= b) or (b < APP_KIT_MID <= a)):
            raw.append((abs(a - b), fs[i], a, b))
    raw.sort(key=lambda r: r[1])
    kept = []
    for item in raw:
        if kept and item[1] - kept[-1][1] <= 45:
            if item[0] > kept[-1][0]:
                kept[-1] = item
        else:
            kept.append(item)
    return [dict(frame=f, reason="appearance", score_before=round(a, 3), score_after=round(b, 3)) for _, f, a, b in kept]


def separate_moments(frames, moment=MOMENT):
    fs = sorted(frames)
    return len(fs) >= 2 and (fs[-1] - fs[0]) >= moment


def number_cuts(clean_reads):
    """clean_reads: list of (frame, number). Split between strong runs of different numbers."""
    ev = sorted(clean_reads)
    runs = []
    for fi, n in ev:
        if runs and runs[-1]["num"] == n:
            runs[-1]["frames"].append(fi)
        else:
            runs.append(dict(num=n, frames=[fi]))
    strong = [r for r in runs if separate_moments(r["frames"])]
    cuts = []
    for a, b in zip(strong, strong[1:]):
        if a["num"] == b["num"]:
            continue
        if a["frames"][-1] >= b["frames"][0]:
            continue
        cut = (a["frames"][-1] + b["frames"][0]) // 2
        cuts.append(dict(frame=cut, reason="number", before=a["num"], after_num=b["num"], midpoint=True))
    return cuts


def apply_cuts(frames, cuts):
    """Return pieces as lists of frames.

    Gap, jump and appearance cuts start a new piece at the cut frame. Number cuts
    are midpoints: the new piece starts at the first frame strictly after the midpoint.
    """
    bounds = []
    frame_set = set(frames)
    for c in cuts:
        if c.get("midpoint"):
            nxt = next((f for f in frames if f > c["frame"]), None)
        else:
            nxt = c["frame"] if c["frame"] in frame_set else next((f for f in frames if f >= c["frame"]), None)
        if nxt is not None and nxt != frames[0]:
            bounds.append(nxt)
    bounds = sorted(set(bounds))
    pieces = []
    start = 0
    idxs = [frames.index(b) for b in bounds if b in frames]
    for ix in idxs + [len(frames)]:
        if ix > start:
            pieces.append(frames[start:ix])
        start = ix
    return pieces


def name_piece(votes, clean_frames):
    """votes: Counter number -> weighted conf. clean_frames: number -> frames with clean reads."""
    if not votes:
        return None
    tot = sum(votes.values())
    top, w = votes.most_common(1)[0]
    if not (w >= 2.0 and w / tot >= 0.65):
        return None
    if not separate_moments(clean_frames.get(top, [])):
        return None
    fulln = {k: len(v) for k, v in clean_frames.items()}
    if any(k != top and n >= 2 and n >= fulln.get(top, 0) for k, n in fulln.items()):
        return None
    return top


def label_of(v):
    if v is None:
        return None
    return str(v[0] if isinstance(v, tuple) else v)


def estimate_scene_motion(tracks_by_id, min_boxes=4):
    """Median frame-to-frame foot displacement of tracks observed on consecutive frames."""
    steps = defaultdict(list)
    for mp in tracks_by_id.values():
        fs = sorted(mp)
        for a, b in zip(fs, fs[1:]):
            if b - a != 1:
                continue
            xa, ya = mp[a]
            xb, yb = mp[b]
            steps[b].append((xb - xa, yb - ya))
    return {b: np.array([_median_small([p[0] for p in v]), _median_small([p[1] for p in v])])
            for b, v in steps.items() if len(v) >= min_boxes}


def parse_reads(raw):
    """Accept {'fi:tid': {'reads': [[txt, cf], ...]}} or a list of {frame, track_id, reads}."""
    out = defaultdict(list)
    if isinstance(raw, dict):
        items = raw.items()
        for k, v in items:
            if ":" in str(k):
                fi, tid = str(k).split(":")
                reads = v.get("reads", v) if isinstance(v, dict) else v
            else:
                continue
            parsed = []
            for item in reads or []:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    parsed.append((str(item[0]), float(item[1])))
            out[(int(tid), int(fi))] = parsed
        return out
    for row in raw or []:
        fi = int(row["frame"])
        tid = int(row["track_id"])
        parsed = []
        for item in row.get("reads") or []:
            parsed.append((str(item[0]), float(item[1])))
        out[(tid, fi)] = parsed
    return out


def parse_kit(raw):
    """Accept {'fi:tid': score or [score, ...]}."""
    out = defaultdict(list)
    if not raw:
        return out
    for k, v in raw.items():
        fi, tid = str(k).split(":")
        score = float(v[0] if isinstance(v, (list, tuple)) else v)
        out[int(tid)].append((int(fi), score))
    for tid in out:
        out[tid].sort()
    return out


def roster_numbers(roster):
    if roster is None:
        return set()
    if isinstance(roster, dict) and "players" in roster:
        players = roster["players"]
        if isinstance(players, dict):
            return {str(int(k)) if str(k).isdigit() else str(k) for k in players}
        nums = set()
        for entry in players:
            n = entry.get("jersey") or entry.get("number") or entry.get("jersey_number")
            if n is not None:
                nums.add(str(int(n)) if str(n).isdigit() else str(n))
        return nums
    if isinstance(roster, dict):
        return {str(int(k)) if str(k).isdigit() else str(k) for k in roster}
    return {str(int(x)) if str(x).isdigit() else str(x) for x in roster}


def full_reads(reads, tid, fi, roster, thr):
    out = []
    for txt, cf in reads.get((tid, fi)) or []:
        txt = str(txt)
        if txt.isdigit() and len(txt) == 2 and (not roster or txt in roster) and cf >= thr:
            out.append((txt, cf))
    return out


def collect_observations(tracks, team="A"):
    """Return obs[tid] = [(fi, bbox, conf)], feet, heights, and all-track foot map."""
    obs = defaultdict(list)
    allt = defaultdict(dict)
    conf_at = {}
    frames = tracks["frames"] if isinstance(tracks, dict) else tracks
    for idx, f in enumerate(frames):
        fi = int(f.get("win_frame", f.get("frame", idx)))
        for t in f.get("tracks", []):
            if t.get("staff"):
                continue
            bb = t["bbox"]
            tid = t["track_id"]
            allt[tid][fi] = ((bb[0] + bb[2]) / 2.0, bb[3])
            conf_at[(fi, tid)] = float(t.get("conf", 1))
            if team is None or t.get("team") == team:
                obs[tid].append((fi, bb, t.get("conf", 1)))
    return obs, allt, conf_at


def split_track(frames, feet, heights, scene, kit_samples, clean_reads, fps=FPS):
    cuts = []
    cuts += gap_cuts(frames)
    cuts += jump_cuts(frames, feet, heights, scene, fps=fps)
    cuts += appearance_cuts(kit_samples)
    cuts += number_cuts(clean_reads)
    parts = apply_cuts(frames, cuts)
    return cuts, parts


def enforce_once_per_frame(drawn, piece_of, clean_support, conf_at):
    """Drop weaker copies when the same number is drawn on two boxes in one frame."""
    byframe = defaultdict(lambda: defaultdict(list))
    for (fi, tid), val in drawn.items():
        num = label_of(val)
        if num is not None:
            byframe[fi][num].append(tid)
    drops = 0
    dups_before = 0
    for fi, m in byframe.items():
        for num, tids in m.items():
            if len(tids) < 2:
                continue
            dups_before += 1

            def strength(tid, fi=fi, num=num):
                i = piece_of.get((tid, fi))
                support = 0 if i is None else clean_support.get(i, {}).get(num, 0)
                return (support, conf_at.get((fi, tid), 0))

            ranked = sorted(tids, key=strength, reverse=True)
            if strength(ranked[0]) == strength(ranked[1]):
                for tid in ranked:
                    if (fi, tid) in drawn:
                        del drawn[(fi, tid)]
                        drops += 1
            else:
                for tid in ranked[1:]:
                    del drawn[(fi, tid)]
                    drops += 1
    dups_after = 0
    seen = defaultdict(lambda: defaultdict(int))
    for (fi, tid), val in drawn.items():
        num = label_of(val)
        if num is not None:
            seen[fi][num] += 1
    for fi, m in seen.items():
        if any(v > 1 for v in m.values()):
            dups_after += 1
    return drops, dups_before, dups_after


def split_and_name(tracks, reads, kit=None, roster=None, team="A", fps=FPS):
    """Split team tracks and draw confirmed two-digit names. Returns a result dict."""
    roster = roster_numbers(roster) if roster is not None else set()
    if reads and isinstance(next(iter(reads), None), tuple):
        parsed_reads = reads
    else:
        parsed_reads = parse_reads(reads or {})
    if kit and isinstance(next(iter(kit), None), int):
        kit_by_tid = kit
    else:
        kit_by_tid = parse_kit(kit or {})

    obs, allt, conf_at = collect_observations(tracks, team=team)
    scene = estimate_scene_motion(allt)

    pieces = []
    split_log = []
    for tid, rows in obs.items():
        rows.sort(key=lambda r: r[0])
        frames = [r[0] for r in rows]
        if not frames:
            continue
        feet = {r[0]: ((r[1][0] + r[1][2]) / 2.0, r[1][3]) for r in rows}
        heights = {r[0]: (r[1][3] - r[1][1]) for r in rows}
        clean = []
        for fi in frames:
            for n, cf in full_reads(parsed_reads, tid, fi, roster, CLEAN):
                clean.append((fi, n))
        cuts, parts = split_track(frames, feet, heights, scene, kit_by_tid.get(tid, []), clean, fps=fps)
        if len(parts) > 1:
            split_log.append(dict(tid=tid, n_pieces=len(parts), cuts=cuts,
                                  pieces=[[p[0], p[-1], len(p)] for p in parts]))
        for p in parts:
            pieces.append(dict(tid=tid, start=p[0], end=p[-1], frames=p))

    piece_of = {}
    for i, s in enumerate(pieces):
        for fi in s["frames"]:
            piece_of[(s["tid"], fi)] = i

    drawn = {}
    names = {}
    clean_support = {}
    for i, s in enumerate(pieces):
        votes = Counter()
        clean_frames = defaultdict(list)
        for fi in s["frames"]:
            for txt, cf in full_reads(parsed_reads, s["tid"], fi, roster, VOTE_MIN):
                votes[txt] += cf
            for txt, cf in full_reads(parsed_reads, s["tid"], fi, roster, CLEAN):
                clean_frames[txt].append(fi)
        ident = name_piece(votes, clean_frames)
        names[i] = ident
        clean_support[i] = {k: len(v) for k, v in clean_frames.items()}
        if ident:
            for fi in s["frames"]:
                drawn[(fi, s["tid"])] = (ident, "piece_confirmed")

    drops, dups_before, dups_after = enforce_once_per_frame(drawn, piece_of, clean_support, conf_at)
    reasons = Counter(c["reason"] for s in split_log for c in s["cuts"])
    return dict(
        drawn=drawn,
        pieces=pieces,
        piece_of=piece_of,
        names=names,
        split_log=split_log,
        clean_support=clean_support,
        conf_at=conf_at,
        scene=scene,
        dups_before=dups_before,
        dups_after=dups_after,
        drops=drops,
        reasons=dict(reasons),
        reads=parsed_reads,
        roster=roster,
    )


def _jsonable_drawn(drawn):
    return {f"{fi}:{tid}": [label_of(v), v[1] if isinstance(v, tuple) and len(v) > 1 else None]
            for (fi, tid), v in drawn.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--reads", required=True)
    ap.add_argument("--kit", default=None)
    ap.add_argument("--roster", default=None)
    ap.add_argument("--team", default="A")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing an existing --out file; the old file is backed up first")
    a = ap.parse_args()
    safe_output.check_write(a.out, a.overwrite)
    tracks = json.load(open(a.tracks))
    reads = json.load(open(a.reads))
    kit = json.load(open(a.kit)) if a.kit else {}
    roster = json.load(open(a.roster)) if a.roster else None
    result = split_and_name(tracks, reads, kit=kit, roster=roster, team=a.team)
    payload = dict(
        pieces=result["pieces"],
        names={str(k): v for k, v in result["names"].items()},
        drawn=_jsonable_drawn(result["drawn"]),
        split_log=result["split_log"],
        reasons=result["reasons"],
        dups_after=result["dups_after"],
    )
    json.dump(payload, safe_output.guarded_open(a.out, "w", a.overwrite), indent=1)
    print(json.dumps(dict(pieces=len(result["pieces"]), named=sum(1 for v in result["names"].values() if v),
                          drawn=len(result["drawn"]), reasons=result["reasons"])))


if __name__ == "__main__":
    main()
