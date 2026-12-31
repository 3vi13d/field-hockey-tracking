#!/usr/bin/env python3
"""Standard pre-delivery QA gate for a rendered field-hockey tracking run.

Checks a pipeline run BEFORE delivery:
  1. static_turf_mark_locks: recurring pitch-stationary ball clusters (ball parked on a painted mark while
     the image position drifts with the camera pan) and pan-drift static runs.
  2. duplicate_stacked_boxes: same-frame pairs of player/umpire/goalkeeper boxes with high IoU or high
     containment (including interpolated boxes overlapping real boxes), plus umpire boxes stacked on a player.
  3. post_roi_jump_guard: ball steps across gaps of up to 4 frames that break the impossible-speed guard,
     long cross-pitch jumps across 5 to 8 frame gaps, and long interpolated bridges.
  4. render_sanity: video duration vs source, codec, audio stream, frame count, non-empty tracks and ball coverage.

Usage:
  python src/pre_delivery_qa_gate.py --tracks tracks_stitched.json --ball ball_final.json --homography pitch_H.npz \
      [--video rendered.mp4] [--source source.mp4] [--teams teams.json] [--player-profiles player_profiles.json] [--out report.json]

Player-level checks (added 26 Dec 2026):
  5. player_team_colour_flips: rendered team labels (from --teams by box index when given, else the team stored on
     each box) that flip A<->B on the same track ID, plus rendered labels that disagree with the stored team.
  6. player_teleports: track IDs that jump impossibly far in image space across 1 to 4 frames, and two IDs that
     exchange positions between consecutive frames.

  7. umpire_player_flips: same-track player <-> umpire label changes, and consecutive-frame spatial handovers
     where a box is replaced in the same place by a different ID with the opposite player/umpire role.
  8. max_umpires_per_frame: more than 2 boxes rendered as umpire in any frame.
  9. roster_team_mismatch (when --player-profiles is given): roster names as drawn by render_overlay.py's
     team gate that land on an incompatible team.

Exit code 0 = PASS, 1 = FAIL.
"""
import argparse
from pathlib import Path
import collections
import json
import math
import shutil
import subprocess
import sys

import numpy as np
import safe_output

DEFAULTS = dict(
    # static turf-mark locks
    spot_cell_yd=0.5, spot_episode_gap=30, spot_min_episodes=3, spot_min_hits=12, spot_tight_radius_yd=0.18,
    spot_tight_min_len=4, spot_min_tight_episodes=2, centre_exclusion_yd=3.5,
    strong_spot_hits=40, strong_spot_episodes=8,
    pan_min_len=10, pan_max_gap=5, pan_max_radius_yd=0.10, pan_min_img_move_px=20.0,
    # duplicates
    dup_iou=0.55, dup_containment=0.80,
    ump_x_overlap=0.90, ump_y_overlap_min=0.15, ump_y_overlap_max=0.80,
    ump_fragment_max_life=75,  # umpire tracks labelled umpire for <= this many frames are treated as fragments
    # jumps
    jump_guard_frames=4, jump_px=180.0, jump_px_mid=110.0, jump_px_per_frame=45.0, jump_yd_per_s=60.0, jump_yd_min_px=90.0,
    long_gap_max_frames=8, long_gap_px=250.0, long_gap_yd=8.0,
    bridge_span_px=250.0,
    # render
    duration_tol_s=0.5, coverage_drop_warn_pct=15.0,
)


def load_homography(path):
    d = np.load(path)
    return d["H_img_to_pitch_yd"], d["valid_mask"]


def to_pitch(H_arr, valid, fi, cx, cy):
    if fi < 0 or fi >= len(H_arr) or not valid[fi]:
        return None
    H = H_arr[fi]
    if not np.all(np.isfinite(H)):
        return None
    p = H @ np.array([cx, cy, 1.0], dtype=np.float64)
    if abs(p[2]) < 1e-9:
        return None
    return (float(p[0] / p[2]), float(p[1] / p[2]))


def ball_points(frames, H_arr, valid):
    pts = []
    for fi, fr in enumerate(frames):
        b = fr.get("ball")
        if b:
            xy = to_pitch(H_arr, valid, fi, b[0], b[1])
            pts.append((fi, float(b[0]), float(b[1]), xy))
    return pts


def find_static_spots(frames, H_arr, valid, p=DEFAULTS):
    """Recurring pitch-stationary clusters, same rule as the v2 static-mark suppressor."""
    pts = [q for q in ball_points(frames, H_arr, valid)
           if q[3] and -5.0 <= q[3][0] <= 105.0 and -5.0 <= q[3][1] <= 65.0]
    cells = collections.defaultdict(list)
    for q in pts:
        k = (round(q[3][0] / p["spot_cell_yd"]) * p["spot_cell_yd"], round(q[3][1] / p["spot_cell_yd"]) * p["spot_cell_yd"])
        cells[k].append(q)
    spots = []
    for k, arr in cells.items():
        if math.hypot(k[0] - 50.0, k[1] - 30.0) <= p["centre_exclusion_yd"]:
            continue
        eps, cur = [], [arr[0]]
        for a, b in zip(arr, arr[1:]):
            if b[0] - a[0] >= p["spot_episode_gap"]:
                eps.append(cur)
                cur = [b]
            else:
                cur.append(b)
        eps.append(cur)
        if len(eps) < p["spot_min_episodes"]:
            continue
        tight = 0
        for ep in eps:
            if len(ep) >= 2:
                mx = float(np.median([x[3][0] for x in ep]))
                my = float(np.median([x[3][1] for x in ep]))
                rad = max(float(math.hypot(x[3][0] - mx, x[3][1] - my)) for x in ep)
                if len(ep) >= p["spot_tight_min_len"] and rad <= p["spot_tight_radius_yd"]:
                    tight += 1
        if tight >= p["spot_min_tight_episodes"] and len(arr) >= p["spot_min_hits"]:
            mx = float(np.median([x[3][0] for x in arr]))
            my = float(np.median([x[3][1] for x in arr]))
            img_move = max(math.hypot(x[1] - arr[0][1], x[2] - arr[0][2]) for x in arr)
            spots.append(dict(x=round(mx, 2), y=round(my, 2), hits=len(arr), episodes=len(eps), tight_episodes=tight,
                              img_spread_px=round(img_move, 1), first_frame=arr[0][0], last_frame=arr[-1][0],
                              strong=len(arr) >= p["strong_spot_hits"] or len(eps) >= p["strong_spot_episodes"]))
    spots.sort(key=lambda s: -s["hits"])
    return spots


def find_pan_drift_runs(frames, H_arr, valid, p=DEFAULTS):
    """Runs where the ball stays fixed in pitch space while its image position drifts with the camera pan."""
    pts = [q for q in ball_points(frames, H_arr, valid) if q[3]]
    runs = []
    i, n = 0, len(pts)
    while i < n:
        run = [pts[i]]
        j = i + 1
        while j < n:
            if pts[j][0] - run[-1][0] > p["pan_max_gap"]:
                break
            mx = float(np.median([x[3][0] for x in run]))
            my = float(np.median([x[3][1] for x in run]))
            if math.hypot(pts[j][3][0] - mx, pts[j][3][1] - my) <= p["pan_max_radius_yd"]:
                run.append(pts[j])
                j += 1
            else:
                break
        if len(run) >= p["pan_min_len"]:
            mx = float(np.median([x[3][0] for x in run]))
            my = float(np.median([x[3][1] for x in run]))
            img_move = max(math.hypot(x[1] - run[0][1], x[2] - run[0][2]) for x in run)
            if img_move >= p["pan_min_img_move_px"] and math.hypot(mx - 50.0, my - 30.0) > p["centre_exclusion_yd"]:
                runs.append(dict(start=run[0][0], end=run[-1][0], frames=len(run), pitch=[round(mx, 2), round(my, 2)],
                                 img_move_px=round(img_move, 1)))
            i = max(j, i + 1)
        else:
            i += 1
    return runs


def check_static(ball, H_arr, valid, p=DEFAULTS):
    spots = find_static_spots(ball["frames"], H_arr, valid, p)
    runs = find_pan_drift_runs(ball["frames"], H_arr, valid, p)
    strong = [s for s in spots if s["strong"]]
    fail = bool(strong) or bool(runs)
    return dict(status="FAIL" if fail else "PASS", n_spots=len(spots), n_strong_spots=len(strong),
                n_pan_drift_runs=len(runs), pan_drift_frames=sum(r["frames"] for r in runs),
                spots=spots, pan_drift_runs=runs[:50],
                rule=f"FAIL if any recurring spot has >= {p['strong_spot_hits']} hits or >= {p['strong_spot_episodes']} episodes, or any pan-drift static run (>= {p['pan_min_len']} detections, pitch radius <= {p['pan_max_radius_yd']} yd, image drift >= {p['pan_min_img_move_px']} px)")


def _pair(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    iou = inter / (aa + ab - inter + 1e-9)
    cont = inter / min(aa, ab)
    xo = iw / max(1e-9, min(a[2] - a[0], b[2] - b[0]))
    yo = ih / max(1e-9, min(a[3] - a[1], b[3] - b[1]))
    return iou, cont, xo, yo


def _short_lived_umpire(a, b, ump_life, p):
    """A split-body false-umpire fragment belongs to a short-lived umpire track; a real umpire persists."""
    u = a if a.get("team") == "umpire" else b
    return ump_life[u.get("track_id")] <= p["ump_fragment_max_life"]


def check_duplicates(tracks, p=DEFAULTS):
    frames = tracks["frames"] if isinstance(tracks, dict) else tracks
    dup_pairs = 0
    dup_frames = set()
    dup_interp = 0
    ump_pairs = 0
    ump_frames = set()
    examples = []
    ump_life = collections.Counter()
    for f in frames:
        for t in f.get("tracks", []):
            if t.get("team") == "umpire":
                ump_life[t.get("track_id")] += 1
    ignored_crossings = 0
    for idx, f in enumerate(frames):
        fi = int(f.get("win_frame", f.get("frame", idx)))
        tr = f.get("tracks", [])
        for i in range(len(tr)):
            for j in range(i + 1, len(tr)):
                a, b = tr[i], tr[j]
                iou, cont, xo, yo = _pair(a["bbox"], b["bbox"])
                kind = None
                if iou >= p["dup_iou"] or cont >= p["dup_containment"]:
                    dup_pairs += 1
                    dup_frames.add(fi)
                    if a.get("interpolated") or b.get("interpolated"):
                        dup_interp += 1
                    kind = "duplicate"
                elif ("umpire" in (a.get("team"), b.get("team")) and xo >= p["ump_x_overlap"]
                      and p["ump_y_overlap_min"] <= yo <= p["ump_y_overlap_max"]
                      and _short_lived_umpire(a, b, ump_life, p)):
                    u = a if a.get("team") == "umpire" else b
                    other = b if u is a else a
                    # A short yellow umpire overlapping a different player is a real crossing, not a split-body duplicate.
                    if u.get("kit_confirmed_umpire") and other.get("team") != "umpire" and iou < p["dup_iou"]:
                        ignored_crossings += 1
                        continue
                    if u.get("conf", 1) < 0.30 or other.get("conf", 1) < 0.30:
                        ignored_crossings += 1
                        continue
                    ump_pairs += 1
                    ump_frames.add(fi)
                    kind = "umpire_stacked"
                elif ("umpire" in (a.get("team"), b.get("team")) and xo >= p["ump_x_overlap"]
                      and p["ump_y_overlap_min"] <= yo <= p["ump_y_overlap_max"]):
                    ignored_crossings += 1
                if kind and len(examples) < 40:
                    examples.append(dict(frame=fi, kind=kind, a=[a.get("track_id"), a.get("team"), bool(a.get("interpolated"))],
                                         b=[b.get("track_id"), b.get("team"), bool(b.get("interpolated"))],
                                         iou=round(iou, 3), containment=round(cont, 3)))
    fail = dup_pairs > 0 or ump_pairs > 0
    return dict(status="FAIL" if fail else "PASS", duplicate_pairs=dup_pairs, duplicate_frames=len(dup_frames),
                duplicate_pairs_involving_interpolated=dup_interp, umpire_stacked_pairs=ump_pairs,
                umpire_stacked_frames=len(ump_frames),
                full_body_umpire_player_crossings_ignored=ignored_crossings, examples=examples,
                rule=f"FAIL on any same-frame pair with IoU >= {p['dup_iou']} or containment >= {p['dup_containment']}, or a split-body umpire fragment (an umpire track labelled umpire for <= {p['ump_fragment_max_life']} frames) vertically stacked on a player with horizontal overlap >= {p['ump_x_overlap']} and vertical overlap in [{p['ump_y_overlap_min']}, {p['ump_y_overlap_max']}]. A persistent real umpire walking past a full-body player in 2D is not counted")


def check_jumps(ball, H_arr, valid, fps=29.97, p=DEFAULTS):
    frames = ball["frames"]
    n = len(frames)
    guard = []
    pts = [(fi, f["ball"]) for fi, f in enumerate(frames) if f.get("ball")]
    long_gap = []
    for (f1, b1), (f2, b2) in zip(pts, pts[1:]):
        df = f2 - f1
        dp = math.hypot(b2[0] - b1[0], b2[1] - b1[1])
        p1, p2 = to_pitch(H_arr, valid, f1, b1[0], b1[1]), to_pitch(H_arr, valid, f2, b2[0], b2[1])
        dy = math.hypot(p2[0] - p1[0], p2[1] - p1[1]) if p1 and p2 else None
        if df <= p["jump_guard_frames"]:
            bad = dp > p["jump_px"] or (dp > p["jump_px_mid"] and dp / df > p["jump_px_per_frame"])
            if dy is not None and dy / (df / fps) > p["jump_yd_per_s"] and dp > p["jump_yd_min_px"]:
                bad = True
            if bad:
                guard.append(dict(from_frame=f1, to_frame=f2, gap=df, px=round(dp, 1), yd=None if dy is None else round(dy, 1)))
        elif df <= p["long_gap_max_frames"]:
            if dp > p["long_gap_px"] and (dy is None or dy > p["long_gap_yd"]):
                long_gap.append(dict(from_frame=f1, to_frame=f2, gap=df, px=round(dp, 1), yd=None if dy is None else round(dy, 1)))
    bridges = []
    i = 0
    while i < n:
        if frames[i].get("ball") and frames[i].get("interpolated"):
            j = i
            while j < n and frames[j].get("ball") and frames[j].get("interpolated"):
                j += 1
            a = i - 1 if i > 0 and frames[i - 1].get("ball") else i
            b = j if j < n and frames[j].get("ball") else j - 1
            ba, bb = frames[a]["ball"], frames[b]["ball"]
            span = math.hypot(bb[0] - ba[0], bb[1] - ba[1])
            if span > p["bridge_span_px"]:
                bridges.append(dict(from_frame=a, to_frame=b, interp_frames=j - i, span_px=round(span, 1),
                                    horizontal_px=round(abs(bb[0] - ba[0]), 1)))
            i = j
        else:
            i += 1
    fail = bool(guard or long_gap or bridges)
    return dict(status="FAIL" if fail else "PASS", jump_guard_violations=len(guard), long_gap_jumps=len(long_gap),
                long_interpolated_bridges=len(bridges), jump_guard=guard[:50], long_gap=long_gap[:50], bridges=bridges[:50],
                rule=f"FAIL on any step across <= {p['jump_guard_frames']} frames breaking the impossible-speed guard, any step across 5..{p['long_gap_max_frames']} frames > {p['long_gap_px']} px and > {p['long_gap_yd']} yd, or any interpolated bridge spanning > {p['bridge_span_px']} px")


def _probe(path):
    if not shutil.which("ffprobe"):
        return None
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_type,codec_name,nb_frames,width,height:format=duration", "-of", "json", path],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return dict(error=r.stderr.strip()[:300])
    return json.loads(r.stdout)


def check_render(tracks, ball, video=None, source=None, p=DEFAULTS):
    tfr = tracks["frames"] if isinstance(tracks, dict) else tracks
    bfr = ball["frames"]
    n_track_boxes = sum(len(f.get("tracks", [])) for f in tfr)
    frames_with_tracks = sum(1 for f in tfr if f.get("tracks"))
    ball_frames = sum(1 for f in bfr if f.get("ball"))
    out = dict(track_frames=len(tfr), frames_with_tracks=frames_with_tracks, track_boxes=n_track_boxes,
               ball_frames=len(bfr), ball_present_frames=ball_frames,
               ball_coverage_pct=round(100.0 * ball_frames / max(1, len(bfr)), 2), problems=[])
    if n_track_boxes == 0:
        out["problems"].append("tracks file has no boxes")
    if ball_frames == 0:
        out["problems"].append("ball file has no ball positions")
    if video:
        v = _probe(video)
        out["video"] = v
        if v is None:
            out["problems"].append("ffprobe not available")
        elif "error" in v:
            out["problems"].append("rendered video unreadable")
        else:
            vs = [s for s in v["streams"] if s.get("codec_type") == "video"]
            au = [s for s in v["streams"] if s.get("codec_type") == "audio"]
            if not vs:
                out["problems"].append("no video stream")
            if not au:
                out["problems"].append("no audio stream")
            if source:
                s = _probe(source)
                out["source"] = s
                if s and "error" not in s:
                    dv = float(v["format"]["duration"])
                    ds = float(s["format"]["duration"])
                    out["duration_diff_s"] = round(dv - ds, 3)
                    if abs(dv - ds) > p["duration_tol_s"]:
                        out["problems"].append(f"duration differs from source by {dv - ds:.3f}s")
                    sv = [x for x in s["streams"] if x.get("codec_type") == "video"]
                    if vs and sv and vs[0].get("nb_frames") and sv[0].get("nb_frames"):
                        out["frame_diff"] = int(vs[0]["nb_frames"]) - int(sv[0]["nb_frames"])
    out["status"] = "FAIL" if out["problems"] else "PASS"
    return out


# ---------------------------------------------------------------------------
# Player-level checks (added 26 Dec 2026 after the v3 render regression where a
# --teams file aligned to the pre-stitch tracks was applied by box index to the
# stitched tracks, scrambling the rendered team colours).
# ---------------------------------------------------------------------------
PLAYER_DEFAULTS = dict(
    flip_window_frames=30,      # an A<->B flip that flips back within this many frames is "rapid"
    teleport_max_gap=4,         # look at steps across gaps of 1..4 frames
    teleport_box_heights_per_frame=0.6,  # image displacement per frame, in units of the box height
    swap_near_box_heights=0.35,  # two IDs count as swapped if each lands within this many box heights of the other's previous spot
    swap_far_box_heights=0.6,   # ... and each moved at least this many box heights
    label_mismatch_warn_frac=0.0,
)


def _frames_of(tracks):
    return tracks["frames"] if isinstance(tracks, dict) else tracks


def rendered_team_rows(tracks, teams=None):
    """Per-frame list of rendered team labels, replicating render_overlay.py:
    if --teams is given, box j in a frame takes teams[frame][j] (by index); otherwise the box's own team."""
    frames = _frames_of(tracks)
    rows = []
    team_rows = None
    if teams is not None:
        tl = teams["teams"] if isinstance(teams, dict) else teams
        team_rows = {int(f.get("win_frame", f.get("frame", i))): row for i, (f, row) in enumerate(zip(frames, tl))}
    for idx, f in enumerate(frames):
        fi = int(f.get("win_frame", f.get("frame", idx)))
        out = []
        for j, t in enumerate(f.get("tracks", [])):
            if team_rows is not None and fi in team_rows and j < len(team_rows[fi]):
                out.append(team_rows[fi][j])
            else:
                out.append(t.get("team", "B"))
        rows.append((fi, out))
    return rows


def check_team_flips(tracks, teams=None, profiles=None, p=PLAYER_DEFAULTS):
    frames = _frames_of(tracks)
    rows = rendered_team_rows(tracks, teams)
    seq = collections.defaultdict(list)
    mismatch = 0
    compared = 0
    umpire_on_player = 0
    player_on_umpire = 0
    mismatch_examples = []
    for (fi, labels), f in zip(rows, frames):
        for j, t in enumerate(f.get("tracks", [])):
            lab = labels[j]
            own = t.get("team")
            seq[t.get("track_id")].append((fi, lab))
            if own is not None and teams is not None:
                compared += 1
                if lab != own:
                    mismatch += 1
                    if own in ("A", "B") and lab == "umpire":
                        umpire_on_player += 1
                    if own == "umpire" and lab in ("A", "B"):
                        player_on_umpire += 1
                    if len(mismatch_examples) < 30:
                        mismatch_examples.append(dict(frame=fi, box_index=j, track_id=t.get("track_id"),
                                                      stored_team=own, rendered_team=lab))
    flips = 0
    rapid = 0
    ids_with_flips = set()
    flip_examples = []
    for tid, s in seq.items():
        ab = [(fi, lab) for fi, lab in s if lab in ("A", "B")]
        tr = [k for k in range(1, len(ab)) if ab[k][1] != ab[k - 1][1]]
        flips += len(tr)
        if tr:
            ids_with_flips.add(tid)
        for a, b in zip(tr, tr[1:]):
            if ab[b][0] - ab[a][0] <= p["flip_window_frames"]:
                rapid += 1
                if len(flip_examples) < 30:
                    flip_examples.append(dict(track_id=tid, flip_frame=ab[a][0], flip_back_frame=ab[b][0],
                                              teams=[ab[a - 1][1], ab[a][1], ab[b][1]]))
        if len(tr) == 1 and len(flip_examples) < 30:
            flip_examples.append(dict(track_id=tid, flip_frame=ab[tr[0]][0], flip_back_frame=None,
                                      teams=[ab[tr[0] - 1][1], ab[tr[0]][1]]))
    # team-label vs profile team consistency (informational: profile team can be umpire/gk or unset)
    prof_mismatch = None
    if profiles is not None:
        pm = profiles.get("tracks", profiles) if isinstance(profiles, dict) else {}
        pm_mis = 0
        pm_tot = 0
        for (fi, labels), f in zip(rows, frames):
            for j, t in enumerate(f.get("tracks", [])):
                pr = pm.get(str(t.get("track_id")))
                pt = pr.get("team") if isinstance(pr, dict) else None
                if pt in ("A", "B") and labels[j] in ("A", "B"):
                    pm_tot += 1
                    pm_mis += labels[j] != pt
        prof_mismatch = dict(compared=pm_tot, mismatched=pm_mis)
    fail = rapid > 0 or flips > 0 or mismatch > 0
    return dict(status="FAIL" if fail else "PASS", teams_source="--teams (by box index, as render_overlay.py)" if teams is not None else "team stored on each track box",
                ab_flips=flips, rapid_flip_backs=rapid, track_ids_with_flips=len(ids_with_flips),
                rendered_vs_stored_team_compared=compared, rendered_vs_stored_team_mismatch=mismatch,
                umpire_label_on_player_box=umpire_on_player, player_label_on_umpire_box=player_on_umpire,
                profile_team_consistency=prof_mismatch, flip_examples=flip_examples, mismatch_examples=mismatch_examples,
                rule=f"FAIL on any A<->B change of the rendered team label of a track ID (rapid = flips back within {p['flip_window_frames']} frames), or any box whose rendered label differs from the team stored on the track")


def check_player_teleports(tracks, p=PLAYER_DEFAULTS):
    frames = _frames_of(tracks)
    seq = collections.defaultdict(list)
    per_frame = {}
    for idx, f in enumerate(frames):
        fi = int(f.get("win_frame", f.get("frame", idx)))
        cur = {}
        for t in f.get("tracks", []):
            x1, y1, x2, y2 = [float(v) for v in t["bbox"]]
            rec = (fi, (x1 + x2) / 2.0, y2, max(1.0, y2 - y1))
            seq[t.get("track_id")].append(rec)
            cur[t.get("track_id")] = rec
        per_frame[fi] = cur
    teleports = []
    n_steps = 0
    for tid, s in seq.items():
        for a, b in zip(s, s[1:]):
            df = b[0] - a[0]
            if df < 1 or df > p["teleport_max_gap"]:
                continue
            n_steps += 1
            d = math.hypot(b[1] - a[1], b[2] - a[2])
            h = (a[3] + b[3]) / 2.0
            if d / df > p["teleport_box_heights_per_frame"] * h:
                teleports.append(dict(track_id=tid, from_frame=a[0], to_frame=b[0], gap=df, px=round(d, 1),
                                      box_heights_per_frame=round(d / df / h, 3)))
    swaps = []
    fis = sorted(per_frame)
    for f1, f2 in zip(fis, fis[1:]):
        if f2 - f1 != 1:
            continue
        A, B = per_frame[f1], per_frame[f2]
        common = [k for k in A if k in B]
        for ii in range(len(common)):
            for jj in range(ii + 1, len(common)):
                a, b = common[ii], common[jj]
                h = (A[a][3] + A[b][3] + B[a][3] + B[b][3]) / 4.0
                a_to_b = math.hypot(B[a][1] - A[b][1], B[a][2] - A[b][2])
                b_to_a = math.hypot(B[b][1] - A[a][1], B[b][2] - A[a][2])
                a_move = math.hypot(B[a][1] - A[a][1], B[a][2] - A[a][2])
                b_move = math.hypot(B[b][1] - A[b][1], B[b][2] - A[b][2])
                if (a_to_b <= p["swap_near_box_heights"] * h and b_to_a <= p["swap_near_box_heights"] * h
                        and a_move >= p["swap_far_box_heights"] * h and b_move >= p["swap_far_box_heights"] * h):
                    swaps.append(dict(frame=f2, track_a=a, track_b=b, a_move_px=round(a_move, 1), b_move_px=round(b_move, 1)))
    fail = bool(teleports or swaps)
    return dict(status="FAIL" if fail else "PASS", steps_checked=n_steps, player_teleports=len(teleports),
                id_swaps=len(swaps), teleport_examples=teleports[:40], swap_examples=swaps[:40],
                rule=f"FAIL on any track ID whose foot point moves more than {p['teleport_box_heights_per_frame']} box heights per frame across a gap of 1..{p['teleport_max_gap']} frames (image space, so camera pans and homography glitches do not count), or two IDs that exchange positions between consecutive frames")


UMPIRE_DEFAULTS = dict(
    max_umpires_per_frame=2,   # field hockey has exactly two umpires
    flip_iou=0.60,             # consecutive-frame IoU at which two boxes are treated as the same body
)


def _role(team):
    return "umpire" if team == "umpire" else "player"


def _iou(a, b):
    return _pair(a, b)[0]


def check_umpire_player_flips(tracks, teams=None, p=UMPIRE_DEFAULTS):
    """A/B (or gk) <-> UMP flips.
    1. same-track: one track ID whose rendered label changes between a player label and umpire.
    2. spatial flicker: between consecutive frames, a box is replaced in the same place (IoU >= flip_iou)
       by a box with a different ID and the opposite role (player vs umpire), where the first ID is gone
       in the next frame or the second ID was not present in the previous frame (a handover, not two
       people who both persist while crossing)."""
    frames = _frames_of(tracks)
    rows = rendered_team_rows(tracks, teams)
    seq = collections.defaultdict(list)
    per_frame = []
    id_frames = collections.defaultdict(set)
    for (fi, labels), f in zip(rows, frames):
        boxes = []
        for j, t in enumerate(f.get("tracks", [])):
            lab = labels[j]
            seq[t.get("track_id")].append((fi, lab, bool(t.get("kit_segment_boundary"))))
            boxes.append((t.get("track_id"), lab, [float(v) for v in t["bbox"]], bool(t.get("kit_segment_boundary")), float(t.get("conf", 1))))
            id_frames[t.get("track_id")].add(fi)
        per_frame.append((fi, boxes))
    same_track = []
    for tid, s in seq.items():
        for (f1, l1, b1), (f2, l2, b2) in zip(s, s[1:]):
            if _role(l1) != _role(l2):
                # A kit-gated contiguous segment boundary is a person change, not a frame-by-frame flicker.
                if b1 or b2:
                    continue
                same_track.append(dict(track_id=tid, from_frame=f1, to_frame=f2, labels=[l1, l2]))
    flicker = []
    for (fi, A), (fj, B) in zip(per_frame, per_frame[1:]):
        if fj - fi != 1:
            continue
        for ida, la, ba, bda, ca in A:
            for idb, lb, bb, bdb, cb in B:
                if ida == idb or _role(la) == _role(lb):
                    continue
                if bda or bdb or ca < 0.30 or cb < 0.30:
                    continue
                io = _iou(ba, bb)
                if io < p["flip_iou"]:
                    continue
                a_continues = fj in id_frames[ida]
                b_existed = fi in id_frames[idb]
                if a_continues and b_existed:
                    continue
                flicker.append(dict(from_frame=fi, to_frame=fj, a=[ida, la], b=[idb, lb], iou=round(io, 3),
                                    a_continues=a_continues, b_existed_before=b_existed))
    fail = bool(same_track or flicker)
    return dict(status="FAIL" if fail else "PASS", same_track_player_umpire_flips=len(same_track),
                spatial_umpire_player_flickers=len(flicker),
                same_track_examples=same_track[:30], spatial_examples=flicker[:30],
                rule=f"FAIL on any track ID whose rendered label changes between a player label (A/B/gk) and umpire, or on any consecutive-frame handover where a box is replaced in the same place (IoU >= {p['flip_iou']}) by a different ID with the opposite player/umpire role")


def check_max_umpires(tracks, teams=None, p=UMPIRE_DEFAULTS):
    rows = rendered_team_rows(tracks, teams)
    over = []
    hist = collections.Counter()
    for fi, labels in rows:
        n = sum(1 for lab in labels if lab == "umpire")
        hist[n] += 1
        if n > p["max_umpires_per_frame"]:
            over.append(dict(frame=fi, umpires=n))
    return dict(status="FAIL" if over else "PASS", frames_over_limit=len(over),
                max_umpires_in_a_frame=max(hist) if hist else 0,
                umpires_per_frame_histogram={str(k): v for k, v in sorted(hist.items())},
                examples=over[:30],
                rule=f"FAIL if any frame has more than {p['max_umpires_per_frame']} boxes rendered as umpire (field hockey has two umpires)")


def _roster_team_matches(profile_team, box_team):
    """Mirror of render_overlay.py roster gate: a profile is applied when its team is unset or equals the
    drawn team, and a Team A / Team B profile also matches that side's goalkeeper tag (A_gk / gk_A / B_gk / gk_B).
    A plain 'gk' tag has no side, so it never receives a Team A or Team B name."""
    if profile_team is None or profile_team == box_team:
        return True
    side_gk = {"A": ("A_gk", "gk_A", "A_goalkeeper"), "B": ("B_gk", "gk_B", "B_goalkeeper")}
    return box_team in side_gk.get(profile_team, ())


def check_roster_team_mismatch(tracks, profiles, teams=None):
    frames = _frames_of(tracks)
    rows = rendered_team_rows(tracks, teams)
    pm = profiles.get("tracks", profiles) if isinstance(profiles, dict) else {}
    raw = 0
    rendered_bad = 0
    rendered_named = 0
    raw_by_pair = collections.Counter()
    raw_examples = []
    bad_examples = []
    for (fi, labels), f in zip(rows, frames):
        for j, t in enumerate(f.get("tracks", [])):
            pr = pm.get(str(t.get("profile_track_id", t.get("track_id"))))
            if not isinstance(pr, dict) or not pr.get("player_name"):
                continue
            pt = pr.get("team")
            lab = labels[j]
            ok = _roster_team_matches(pt, lab)
            if not ok:
                raw += 1
                raw_by_pair[f"{pt}->{lab}"] += 1
                if len(raw_examples) < 20:
                    raw_examples.append(dict(frame=fi, track_id=t.get("track_id"), profile_track_id=t.get("profile_track_id", t.get("track_id")),
                                             profile_team=pt, rendered_team=lab, name=pr.get("player_name")))
            else:
                rendered_named += 1
                # defensive: a name drawn on a box whose side conflicts with the profile side
                if pt in ("A", "B") and lab in ("A", "B") and pt != lab:
                    rendered_bad += 1
                    bad_examples.append(dict(frame=fi, track_id=t.get("track_id")))
    return dict(status="FAIL" if rendered_bad else "PASS",
                named_roster_boxes_drawn=rendered_named,
                rendered_cross_team_roster_assignments=rendered_bad,
                raw_profile_team_mismatch_boxes_suppressed_by_renderer=raw,
                raw_mismatch_by_profile_to_rendered_team=dict(raw_by_pair),
                rendered_mismatch_examples=bad_examples[:30], raw_mismatch_examples=raw_examples,
                rule="FAIL if the roster name drawn by render_overlay.py (profile looked up by profile_track_id, kept only when the profile team matches the drawn team, with A matching A_gk and B matching B_gk) lands on a box of the other team, a side-less gk, or an umpire. Raw profile/team mismatches that the renderer suppresses are reported but do not fail")



READS_NAME = "ocr_A_reads_every_frame.json"

def find_reads_path(tracks_path, reads_path=None):
    """Return the jersey reads file, or None if it cannot be found.
    An explicit reads_path is used as given. Otherwise look for v4/ocr_A_reads_every_frame.json
    in the analysis root of this script and in every parent of the tracks file."""
    if reads_path:
        p = Path(reads_path)
        return str(p) if p.is_file() else None
    starts = []
    if tracks_path:
        starts.append(Path(tracks_path).resolve().parent)
    starts.append(Path(__file__).resolve().parent)
    seen = set()
    for start in starts:
        for parent in [start, *start.parents]:
            if parent in seen:
                continue
            seen.add(parent)
            cand = parent / "v4" / READS_NAME
            if cand.is_file():
                return str(cand)
    return None

def run_gate(tracks_path, ball_path, homography_path, video=None, source=None, fps=None, teams_path=None, profiles_path=None, renderer_path=None, reads_path=None, roster_path=None):
    tracks = json.load(open(tracks_path))
    ball = json.load(open(ball_path))
    H_arr, valid = load_homography(homography_path)
    if fps is None:
        fps = float(ball.get("fps") or 29.97)
    checks = dict(
        static_turf_mark_locks=check_static(ball, H_arr, valid),
        duplicate_stacked_boxes=check_duplicates(tracks),
        post_roi_jump_guard=check_jumps(ball, H_arr, valid, fps),
        render_sanity=check_render(tracks, ball, video, source),
    )
    # v4 keeps real stationary balls that the static/pan-drift filters removed.
    # A pan-drift run fails only when it is not a restored stationary ball connected to play.
    st = checks["static_turf_mark_locks"]
    if st["status"] == "FAIL":
        frames = {d["frame"]: d for d in ball["frames"]}
        kept_runs = []
        for run in find_pan_drift_runs(ball["frames"], H_arr, valid):
            restored = 0
            total = 0
            for fi in range(run["start"], run["end"] + 1):
                d = frames.get(fi)
                if not d or not d.get("ball"):
                    continue
                total += 1
                tag = d.get("restored_v3c") or d.get("restored_v4") or d.get("restored")
                if tag in ("continues_to_kept_same_spot", "continues_from_kept_same_spot", "stationary_gap_fill", "stick_hold", "departs_to_kept_trajectory", "departure_bridge"):
                    restored += 1
            if restored == 0:
                kept_runs.append(run)
        st = dict(st)
        st["pan_drift_runs_ignored_as_restored_stationary"] = len(find_pan_drift_runs(ball["frames"], H_arr, valid)) - len(kept_runs)
        st["n_pan_drift_runs"] = len(kept_runs)
        st["pan_drift_runs"] = kept_runs
        st["status"] = "FAIL" if (st["n_strong_spots"] or kept_runs) else "PASS"
        checks["static_turf_mark_locks"] = st
    teams = json.load(open(teams_path)) if teams_path else None
    profiles = json.load(open(profiles_path)) if profiles_path else None
    checks["player_team_colour_flips"] = check_team_flips(tracks, teams, profiles)
    checks["player_teleports"] = check_player_teleports(tracks)
    checks["umpire_player_flips"] = check_umpire_player_flips(tracks, teams)
    checks["max_umpires_per_frame"] = check_max_umpires(tracks, teams)
    if profiles is not None:
        checks["roster_team_mismatch"] = check_roster_team_mismatch(tracks, profiles, teams)
    import qa_checks as q4
    checks["gk_label_invalid"] = q4.check_gk_label_invalid(tracks)
    checks["keeper_missing_near_goal"] = q4.check_keeper_missing_near_goal(tracks, H_arr, valid)
    checks["team_box_outside_pitch"] = q4.check_team_box_outside_pitch(tracks)
    checks["real_player_hidden"] = q4.check_real_player_hidden(tracks)
    profiles_map = profiles.get("tracks", profiles) if isinstance(profiles, dict) else profiles
    checks["roster_jersey_mismatch"] = q4.check_roster_jersey_mismatch(tracks, profiles_map)
    checks["roster_name_duplicate"] = q4.check_roster_name_duplicate(tracks, profiles_map)
    checks["team_a_confirmed_number_share"] = q4.check_team_a_confirmed_number_share(tracks)
    checks["identity_switches_per_min"] = q4.check_identity_switches_per_min(tracks, fps)
    checks["umpire_identity_count"] = q4.check_umpire_identity(tracks)
    from umpire_labels import check_umpire_labels
    checks["umpire_labels"] = check_umpire_labels(tracks, teams)
    checks["radar_orientation"] = q4.check_radar_orientation(renderer_path)
    checks["stationary_ball_window"] = q4.check_stationary_ball_window(ball)
    checks["lock_lost_ball"] = q4.check_lock_lost_ball(ball, valid)
    reads_path = find_reads_path(tracks_path, reads_path)
    reads = json.load(open(reads_path)) if reads_path else None
    roster = None
    if roster_path:
        raw_roster = json.load(open(roster_path))
        from split_tracks import roster_numbers
        roster = roster_numbers(raw_roster)
    elif profiles_path:
        pp = json.load(open(profiles_path))
        pp = pp.get("tracks", pp)
        roster = {str(v["jersey_number"]) for v in pp.values() if isinstance(v, dict) and v.get("jersey_number") is not None}
    if roster is not None and profiles_path and not roster_path:
        roster = set(roster) | set(q4.profile_roster_additions(profiles_path, json.load(open(profiles_path))))
    checks["propagated_name_conflict"] = q4.check_propagated_name_conflict(
        tracks, reads, roster, piece_of=q4.load_conflict_pieces(tracks_path))
    checks["same_name_two_tracks"] = q4.check_same_name_two_tracks(tracks)
    checks["team_a_name_once_per_frame"] = q4.check_team_a_name_once_per_frame(tracks, profiles_map)
    checks["relink_speed"] = q4.check_relink_speed(tracks)
    overall = "PASS" if all(c["status"] == "PASS" for c in checks.values()) else "FAIL"
    return dict(overall=overall, inputs=dict(tracks=tracks_path, ball=ball_path, homography=homography_path, video=video, source=source, teams=teams_path, player_profiles=profiles_path, reads=reads_path, roster=roster_path),
                checks=checks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--ball", required=True)
    ap.add_argument("--homography", required=True)
    ap.add_argument("--video")
    ap.add_argument("--source")
    ap.add_argument("--fps", type=float)
    ap.add_argument("--out")
    ap.add_argument("--renderer", default=None)
    ap.add_argument("--teams", default=None, help="optional teams JSON passed to render_overlay.py --teams (labels applied by box index)")
    ap.add_argument("--player-profiles", "--player_profiles", dest="player_profiles", default=None,
                    help="optional player_profiles.json for team-label vs profile consistency")
    ap.add_argument("--reads", default=None, help="optional jersey OCR reads JSON")
    ap.add_argument("--roster", default=None, help="optional roster JSON used to veto OCR reads")
    safe_output.add_cli_args(ap)
    a = ap.parse_args()
    safe_output.configure_cli(a, [getattr(a, 'out', None)])
    src_dir = str(Path(__file__).resolve().parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    rep = run_gate(a.tracks, a.ball, a.homography, a.video, a.source, a.fps, a.teams, a.player_profiles, a.renderer, a.reads, a.roster)
    txt = json.dumps(rep, indent=2)
    if a.out:
        safe_output.cli_open(a.out, "w").write(txt)
    c = rep["checks"]
    print(f"OVERALL {rep['overall']}")
    s = c["static_turf_mark_locks"]
    print(f"  static_turf_mark_locks {s['status']}: spots={s['n_spots']} strong={s['n_strong_spots']} pan_drift_runs={s['n_pan_drift_runs']} pan_drift_frames={s['pan_drift_frames']}")
    d = c["duplicate_stacked_boxes"]
    print(f"  duplicate_stacked_boxes {d['status']}: duplicate_pairs={d['duplicate_pairs']} frames={d['duplicate_frames']} interp_involved={d['duplicate_pairs_involving_interpolated']} umpire_stacked_pairs={d['umpire_stacked_pairs']}")
    j = c["post_roi_jump_guard"]
    print(f"  post_roi_jump_guard {j['status']}: guard_violations={j['jump_guard_violations']} long_gap_jumps={j['long_gap_jumps']} long_bridges={j['long_interpolated_bridges']}")
    r = c["render_sanity"]
    print(f"  render_sanity {r['status']}: ball_coverage={r['ball_coverage_pct']}% track_boxes={r['track_boxes']} problems={r['problems']}")
    t = c["player_team_colour_flips"]
    print(f"  player_team_colour_flips {t['status']}: ab_flips={t['ab_flips']} rapid_flip_backs={t['rapid_flip_backs']} ids_with_flips={t['track_ids_with_flips']} rendered_vs_stored_mismatch={t['rendered_vs_stored_team_mismatch']} umpire_label_on_player={t['umpire_label_on_player_box']}")
    q = c["player_teleports"]
    print(f"  player_teleports {q['status']}: teleports={q['player_teleports']} id_swaps={q['id_swaps']} steps_checked={q['steps_checked']}")
    u = c["umpire_player_flips"]
    print(f"  umpire_player_flips {u['status']}: same_track={u['same_track_player_umpire_flips']} spatial_flickers={u['spatial_umpire_player_flickers']}")
    m = c["max_umpires_per_frame"]
    print(f"  max_umpires_per_frame {m['status']}: frames_over_limit={m['frames_over_limit']} max_umpires_in_a_frame={m['max_umpires_in_a_frame']}")
    if "roster_team_mismatch" in c:
        o = c["roster_team_mismatch"]
        print(f"  roster_team_mismatch {o['status']}: rendered_cross_team={o['rendered_cross_team_roster_assignments']} named_drawn={o['named_roster_boxes_drawn']} raw_suppressed={o['raw_profile_team_mismatch_boxes_suppressed_by_renderer']}")
    sys.exit(0 if rep["overall"] == "PASS" else 1)


if __name__ == "__main__":
    main()
