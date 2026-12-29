"""QA v6 checks: goalkeeper position checks and drawn-output regression cases.

New module for the v6 pre-delivery QA gate (pre_delivery_qa_gate_v6.py). The v5 gate and checks
are not changed.

Pitch coordinates: the homography puts the hockey sidelines at y = -3.333 and y = 56.667, so the
goal centre is y = 26.667 (confirmed on game A and game B: player foot points run from about
y = 0 to y = 53, median about 27).

Every check returns a dict with a status of PASS, FAIL or NOT_APPLICABLE. A required input that is
missing or empty gives FAIL with a reason.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from owner_corrections import load_owner_corrections  # noqa: E402

GOAL_CENTRE_Y = 26.6667
GOAL_HALF_W = 2.0
CIRCLE_R = 16.0
PITCH_LEN = 100.0
OUTSIDE_MARGIN_YD = 1.0
MAX_MISSING_H_SHARE = 0.05
MIN_CONF = 0.30
RANK = {"pass": 2, "partial": 1, "fail": 0, "absent": -1}


def visible(t):
    return t.get("conf", 1) >= MIN_CONF and not t.get("staff")


def is_gk(team):
    return team in ("gk", "A_gk", "B_gk", "gk_A", "gk_B", "A_goalkeeper", "B_goalkeeper")


def project(H_arr, valid, fi, x, y):
    if H_arr is None or fi < 0 or fi >= len(H_arr) or not valid[fi]:
        return None
    H = H_arr[fi]
    if not np.all(np.isfinite(H)):
        return None
    p = H @ np.array([x, y, 1.0], dtype=np.float64)
    if abs(p[2]) < 1e-9:
        return None
    return float(p[0] / p[2]), float(p[1] / p[2])


def foot(t):
    x1, y1, x2, y2 = t["bbox"]
    return (x1 + x2) / 2.0, y2


def circle_distance(x, y, end):
    """Distance in yards from pitch point (x, y) to the shooting circle at one end (0 = left, 1 = right).

    The circle is every point within CIRCLE_R of the goal mouth segment. Returns 0 inside."""
    gx = 0.0 if end == 0 else PITCH_LEN
    dy = max(0.0, abs(y - GOAL_CENTRE_Y) - GOAL_HALF_W)
    dx = abs(x - gx)
    return max(0.0, math.hypot(dx, dy) - CIRCLE_R)


def nearest_circle_distance(x, y):
    return min(circle_distance(x, y, 0), circle_distance(x, y, 1))


def goal_in_view(H_arr, valid, fi, end, width, height):
    """True if a goal post of this end projects inside the image."""
    if fi < 0 or fi >= len(H_arr) or not valid[fi]:
        return False
    try:
        Hi = np.linalg.inv(H_arr[fi])
    except np.linalg.LinAlgError:
        return False
    gx = 0.0 if end == 0 else PITCH_LEN
    for py in (GOAL_CENTRE_Y - GOAL_HALF_W, GOAL_CENTRE_Y + GOAL_HALF_W):
        p = Hi @ np.array([gx, py, 1.0])
        if abs(p[2]) < 1e-9:
            continue
        u, v = p[0] / p[2], p[1] / p[2]
        if p[2] > 0 and 0 <= u < width and 0 <= v < height:
            return True
    return False


def _frames(tracks):
    return tracks["frames"] if isinstance(tracks, dict) else tracks


AREA_25_YD = 25.0


def check_gk_outside_circle(tracks, H_arr, valid, margin_yd=OUTSIDE_MARGIN_YD,
                            max_missing_share=MAX_MISSING_H_SHARE, area_yd=AREA_25_YD):
    """HARD FAIL on any visible GK box beyond its own 25-yard line (plus margin_yd), per NFHS Rule 1-7.

    GK boxes outside the shooting circle but inside their own 25-yard area are a warning only: keepers
    may legally leave the circle, so being outside the circle alone is not a failure. The GK label carries no team, so each GK track's own end is the end nearer the
    median pitch x of that track's visible boxes. Also FAIL when the homography is missing or invalid
    on more than max_missing_share of frames with a visible GK."""
    rule = (f"FAIL if any visible GK box is more than {area_yd + margin_yd} yd from its own goal line, "
            f"i.e. beyond its own {area_yd:.0f}-yard line plus {margin_yd} yd homography tolerance; "
            f"WARNING (not fail) for GK boxes outside the shooting circle but inside the {area_yd:.0f} yd area; "
            f"FAIL if the homography is missing on more than {max_missing_share:.0%} of frames with a visible GK")
    if H_arr is None or valid is None:
        return dict(status="FAIL", reason="homography missing", rule=rule)
    frames = _frames(tracks)
    if not frames:
        return dict(status="FAIL", reason="tracks empty", rule=rule)
    gk_frames = 0
    missing = 0
    boxes = []
    for idx, f in enumerate(frames):
        fi = int(f.get("win_frame", f.get("frame", idx)))
        gks = [t for t in f.get("tracks", []) if is_gk(t.get("team")) and visible(t)]
        if not gks:
            continue
        gk_frames += 1
        if fi >= len(H_arr) or not valid[fi]:
            missing += 1
            continue
        for t in gks:
            fx, fy = foot(t)
            p = project(H_arr, valid, fi, fx, fy)
            if p is None:
                missing += 1
                continue
            boxes.append((fi, t["track_id"], p[0], p[1]))
    xs_by_track = {}
    for _, tid, x, _ in boxes:
        xs_by_track.setdefault(tid, []).append(x)
    end_of = {tid: (0 if float(np.median(xs)) < PITCH_LEN / 2 else 1) for tid, xs in xs_by_track.items()}
    beyond = []
    beyond_by_track = Counter()
    warn_by_track = Counter()
    warn_examples = []
    for fi, tid, x, y in boxes:
        end = end_of[tid]
        from_goal = x if end == 0 else PITCH_LEN - x
        rec = dict(frame=fi, track_id=tid, own_end="left" if end == 0 else "right",
                   pitch=[round(x, 2), round(y, 2)], from_own_goal_line_yd=round(from_goal, 2),
                   outside_circle_yd=round(circle_distance(x, y, end), 2))
        if from_goal > area_yd + margin_yd:
            beyond_by_track[tid] += 1
            if len(beyond) < 40:
                beyond.append(rec)
        elif circle_distance(x, y, end) > margin_yd:
            warn_by_track[tid] += 1
            if len(warn_examples) < 40:
                warn_examples.append(rec)
    share = missing / gk_frames if gk_frames else 0.0
    reasons = []
    if beyond_by_track:
        reasons.append(f"{sum(beyond_by_track.values())} GK boxes beyond their own {area_yd:.0f}-yard line "
                       f"(+{margin_yd} yd)")
    if share > max_missing_share:
        reasons.append(f"homography missing on {missing} of {gk_frames} frames with a visible GK ({share:.1%})")
    n_warn = sum(warn_by_track.values())
    warning = (f"{n_warn} GK boxes outside the circle but inside their own {area_yd:.0f} yd area "
               f"(warning only)") if n_warn else None
    return dict(status="FAIL" if reasons else "PASS", reason="; ".join(reasons) or None, warning=warning,
                gk_frames=gk_frames, gk_boxes_checked=len(boxes), gk_frames_without_homography=missing,
                missing_homography_share=round(share, 4),
                beyond_own_25_boxes=sum(beyond_by_track.values()),
                beyond_own_25_by_track={str(k): v for k, v in beyond_by_track.most_common()},
                outside_circle_inside_25_boxes=n_warn,
                outside_circle_inside_25_by_track={str(k): v for k, v in warn_by_track.most_common()},
                own_end_by_track={str(k): ("left" if v == 0 else "right") for k, v in end_of.items()},
                outside_circle_boxes=sum(beyond_by_track.values()) + n_warn,
                examples=beyond, warning_examples=warn_examples, rule=rule)


def check_keeper_missing_near_goal(tracks, H_arr, valid, width=1920, height=1080,
                                   margin_yd=OUTSIDE_MARGIN_YD, max_missing_share=MAX_MISSING_H_SHARE,
                                   max_bad_share=0.0):
    """FAIL when a goal is in view and no visible GK box is inside that goal's shooting circle.

    A goal is in view when one of its posts projects inside the image. The GK box must be the one by
    that goal: inside that end's circle (plus margin)."""
    rule = (f"FAIL if a goal is in view and no visible GK box is inside that goal's shooting circle "
            f"(+{margin_yd} yd), on more than {max_bad_share:.0%} of frames with a goal in view; FAIL if the "
            f"homography is missing on more than {max_missing_share:.0%} of frames")
    if H_arr is None or valid is None:
        return dict(status="FAIL", reason="homography missing", rule=rule)
    frames = _frames(tracks)
    if not frames:
        return dict(status="FAIL", reason="tracks empty", rule=rule)
    seen = 0
    bad = 0
    missing = 0
    gk_elsewhere = 0
    examples = []
    per_end = Counter()
    for idx, f in enumerate(frames):
        fi = int(f.get("win_frame", f.get("frame", idx)))
        if fi >= len(H_arr) or not valid[fi]:
            missing += 1
            continue
        ends = [e for e in (0, 1) if goal_in_view(H_arr, valid, fi, e, width, height)]
        if not ends:
            continue
        gk_pts = []
        for t in f.get("tracks", []):
            if is_gk(t.get("team")) and visible(t):
                fx, fy = foot(t)
                p = project(H_arr, valid, fi, fx, fy)
                if p is not None:
                    gk_pts.append(p)
        for e in ends:
            seen += 1
            if any(circle_distance(p[0], p[1], e) <= margin_yd for p in gk_pts):
                continue
            bad += 1
            per_end["left" if e == 0 else "right"] += 1
            if gk_pts:
                gk_elsewhere += 1
            if len(examples) < 20:
                examples.append(dict(frame=fi, goal="left" if e == 0 else "right", gk_boxes_elsewhere=len(gk_pts)))
    n = len(frames)
    miss_share = missing / n if n else 1.0
    bad_share = bad / seen if seen else 0.0
    reasons = []
    if seen == 0:
        reasons.append("no frame with a goal in view was found; cannot check keepers")
    if bad_share > max_bad_share:
        reasons.append(f"{bad} of {seen} goal-in-view frames have no GK box inside that goal's circle")
    if miss_share > max_missing_share:
        reasons.append(f"homography missing on {missing} of {n} frames ({miss_share:.1%})")
    return dict(status="FAIL" if reasons else "PASS", reason="; ".join(reasons) or None,
                goal_in_view_frames=seen, frames_without_gk_in_circle=bad,
                frames_with_gk_elsewhere=gk_elsewhere, by_goal=dict(per_end),
                frames_without_homography=missing, missing_homography_share=round(miss_share, 4),
                goal_centre_y_yd=GOAL_CENTRE_Y, examples=examples, rule=rule)


def not_applicable(game, what):
    return dict(status="NOT_APPLICABLE", reason=f"no {what} case list for {game}",
                rule=f"NOT_APPLICABLE when {game} has no {what} case list")


def check_gk_label_invalid(tracks, case, game):
    if not case or not case.get("forbidden_gk_track_ids"):
        return not_applicable(game, "forbidden GK track")
    ids = set(case["forbidden_gk_track_ids"])
    bad = []
    for f in _frames(tracks):
        for t in f["tracks"]:
            if t["track_id"] in ids and is_gk(t.get("team")) and visible(t):
                bad.append((f["win_frame"], t["track_id"]))
    return dict(status="FAIL" if bad else "PASS", invalid_gk_frames=len(bad), forbidden_gk_track_ids=sorted(ids),
                examples=bad[:10], rule="FAIL if a listed field-player track is labelled gk")


def check_real_player_hidden(tracks, case, game):
    if not case or not (case.get("must_visible") or case.get("must_hide")):
        return not_applicable(game, "real player hidden")
    must_visible = set(case.get("must_visible", []))
    must_hide = set(case.get("must_hide", []))
    hidden = []
    drawn_hide = Counter()
    for f in _frames(tracks):
        for t in f["tracks"]:
            if t["track_id"] in must_visible and t.get("staff"):
                hidden.append((f["win_frame"], t["track_id"]))
            if t["track_id"] in must_hide and visible(t):
                drawn_hide[t["track_id"]] += 1
    fail = bool(hidden or drawn_hide)
    return dict(status="FAIL" if fail else "PASS", must_visible_hidden_frames=len(hidden),
                must_hide_still_drawn=sorted([k, v] for k, v in drawn_hide.items()), examples=hidden[:10],
                rule="FAIL if a listed real player is hidden, or a listed bench/coach track is still drawn")


def check_stationary_ball_window(ball, case, game):
    if not case:
        return not_applicable(game, "stationary ball window")
    frames = {d["frame"]: d for d in ball["frames"]}
    if not frames:
        return dict(status="FAIL", reason="ball file empty")
    lo, hi = case["first_frame"], case["last_frame"]
    if hi > max(frames):
        return dict(status="FAIL", reason=f"ball file ends at frame {max(frames)}, before the window {lo}-{hi}")
    missing = [fi for fi in range(lo, hi + 1) if not frames.get(fi, {}).get("ball")]
    turf = [fi for fi in case.get("turf_mark_frames", []) if frames.get(fi, {}).get("ball")]
    fail = bool(missing or turf)
    return dict(status="FAIL" if fail else "PASS", missing_in_window=len(missing), turf_marks_kept=turf,
                examples=missing[:10],
                rule=f"FAIL if the stationary ball is missing anywhere in f{lo}-{hi}, or a listed turf mark is kept")


# ---------------------------------------------------------------- drawn-output regression cases

def load_drawn(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["drawn"] if isinstance(d, dict) and "drawn" in d else d


def _label(v):
    if v is None:
        return None
    return str(v[0] if isinstance(v, (tuple, list)) else v)


def _index(tracks):
    return {f["win_frame"]: {t["track_id"]: t for t in f["tracks"]} for f in _frames(tracks)}


def _visible_label(idx, drawn, fi, tid):
    """Drawn number on a box as it appears on screen: box drawn (conf >= 0.30, not staff) and team A."""
    t = idx.get(fi, {}).get(tid)
    if t is None or not visible(t) or t.get("team") != "A":
        return None
    return _label(drawn.get((fi, tid)))


def score_game_a_cases(gt, drawn, tracks, rules=None):
    if rules is None:
        rules = load_owner_corrections()
    """the owner's 18 game A corrections scored on the final drawn output, plus the #21 00:44-00:45 handoff."""
    idx = _index(tracks)
    rows = []
    for x in gt["identity"]:
        if x.get("case_type") == "coverage" or x.get("status") == "superseded":
            continue
        if x.get("source") != rules["correction_source"] and not x.get("case_type"):
            continue
        cid = x["id"]
        tid = x.get("track_id")
        fr = list(x.get("frames") or [])
        ctype = x.get("case_type")
        truth = x.get("truth_number")
        noted = x.get("drawn_label_noted")
        if cid in rules["expand_frame_range_ids"] and len(fr) == 2:
            fr = list(range(fr[0], fr[1] + 1))
        if ctype == "frame_invariant":
            if cid == "reg_f2068_at_most_one_21":
                n21 = sum(1 for t in idx.get(2068, {}).values()
                          if visible(t) and _label(drawn.get((2068, t["track_id"]))) == "21")
                ok = n21 <= 1
            else:
                bad = 0
                for fi in range(2087, 2105):
                    n21 = sum(1 for t in idx.get(fi, {}).values()
                              if visible(t) and _label(drawn.get((fi, t["track_id"]))) == "21")
                    bad += n21 > 1
                ok = bad == 0 and _visible_label(idx, drawn, 2090, 67) == "21"
            rows.append(dict(id=cid, status="pass" if ok else "fail", kind="frame_invariant"))
            continue
        if ctype == "split_regression":
            later = [_visible_label(idx, drawn, fi, 1143) for fi in range(2087, 2391)]
            ok = all(v != "21" for v in later)
            rows.append(dict(id=cid, status="pass" if ok else "fail", kind="split_regression"))
            continue
        vals = [_visible_label(idx, drawn, fi, tid) for fi in fr]
        if ctype == "wrong_name_regression":
            # the wrong number must not be drawn; a bare box is acceptable here
            wrong = str(x["truth_not_number"]) if x.get("truth_not_number") is not None else (
                str(noted) if noted and str(noted).isdigit() else None)
            good = [v != wrong for v in vals]
            kind = "wrong_name_not_drawn"
        else:
            # the owner's correction asks for the right name: it must be drawn on screen
            good = [v == str(truth) for v in vals]
            kind = "expected_name_drawn"
        share = sum(good) / len(good) if good else 0.0
        status = "absent" if not good else ("pass" if share >= 0.8 else ("partial" if any(good) else "fail"))
        rows.append(dict(id=cid, status=status, kind=kind, truth=truth, share=round(share, 3),
                         drawn=dict(Counter(v if v is not None else "unnamed_or_not_drawn" for v in vals))))
    hand = [_visible_label(idx, drawn, fi, 1143) for fi in range(1366, 1556)]
    named = sum(v == "21" for v in hand)
    share = named / len(hand)
    rows.append(dict(id=rules["handoff_row_id"], status="pass" if share >= 0.8 else ("partial" if named else "fail"),
                     kind="expected_name_drawn", truth="21", share=round(share, 3), frames=[1366, 1555],
                     drawn=dict(Counter(v if v is not None else "unnamed_or_not_drawn" for v in hand))))
    return rows


def compare_cases(now, base, accepted=()):
    """Cases whose result is worse than the promoted base and not an accepted trade-off."""
    b = {r["id"]: r["status"] for r in base}
    worse, accepted_worse = [], []
    for r in now:
        s0 = b.get(r["id"])
        if s0 is None:
            continue
        if RANK[r["status"]] < RANK[s0]:
            (accepted_worse if r["id"] in accepted else worse).append(
                dict(id=r["id"], base=s0, now=r["status"]))
    return worse, accepted_worse
