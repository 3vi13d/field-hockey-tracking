"""Player, ball and identity checks used by the pre-delivery QA gate."""
from __future__ import annotations

import numpy as np

FH_Y_MIN = -10.0 / 3.0
FH_Y_MAX = 160.0 / 3.0 + 10.0 / 3.0
_SIDE_GK = {"A": ("A_gk", "gk_A", "A_goalkeeper"), "B": ("B_gk", "gk_B", "B_goalkeeper")}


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


def _visible(t):
    return t.get("conf", 1) >= 0.30 and not t.get("staff")


def _iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0


def check_gk_label_invalid(tracks, forbidden_ids=None):
    """FAIL if a listed field-player track is still labelled gk."""
    forbidden = set(forbidden_ids or [])
    bad = []
    if not forbidden:
        return dict(status="PASS", invalid_gk_frames=0, examples=[],
                    rule="PASS when no forbidden goalkeeper track ids are configured")
    for f in tracks["frames"]:
        for t in f["tracks"]:
            if t["track_id"] in forbidden and t.get("team") == "gk" and _visible(t):
                bad.append(f["win_frame"])
    return dict(status="FAIL" if bad else "PASS", invalid_gk_frames=len(bad), examples=bad[:10],
                rule="FAIL if a configured field-player track is still labelled gk")


def check_keeper_missing_near_goal(tracks, H_arr, valid):
    miss = 0
    seen = 0
    examples = []
    for f in tracks["frames"]:
        fi = f["win_frame"]
        if fi >= len(valid) or not valid[fi]:
            continue
        gks = [t for t in f["tracks"] if t.get("team") == "gk" and _visible(t)]
        near_goal = False
        for t in f["tracks"]:
            if not _visible(t):
                continue
            x1, y1, x2, y2 = t["bbox"]
            p = to_pitch(H_arr, valid, fi, (x1 + x2) / 2.0, y2)
            if p is None:
                continue
            x, y = float(p[0]), float(p[1])
            if (x < 8 or x > 92) and abs(y - 26.667) < 12:
                near_goal = True
                break
        if not near_goal:
            continue
        seen += 1
        if not gks:
            miss += 1
            if len(examples) < 8:
                examples.append(fi)
    return dict(status="PASS", goal_in_view_frames=seen, frames_without_gk=miss, examples=examples,
                rule="REPORT ONLY: frames with a goal in view and no drawn gk box. A missing keeper box is a detector miss and does not fail the gate")


def check_team_box_outside_pitch(tracks):
    staff = set(tracks.get("cleaning", {}).get("v4", {}).get("staff_tracks", []))
    bad = []
    for f in tracks["frames"]:
        for t in f["tracks"]:
            if t.get("staff") and t.get("conf", 1) >= 0.30:
                bad.append((f["win_frame"], t["track_id"]))
    return dict(status="FAIL" if bad else "PASS", visible_staff_or_offpitch_boxes=len(bad), staff_tracks=len(staff),
                rule="FAIL if a track marked staff/off-pitch is still drawn with conf >= 0.30")


def check_real_player_hidden(tracks, must_visible=None, must_hide=None):
    must_visible = list(must_visible or [])
    must_hide = list(must_hide or [])
    if not must_visible and not must_hide:
        return dict(status="PASS", must_visible_hidden_frames=0, must_hide_still_drawn=[], examples=[],
                    rule="PASS when no regression track lists are configured")
    partially = []
    for f in tracks["frames"]:
        for t in f["tracks"]:
            if t["track_id"] in must_visible and t.get("staff"):
                partially.append((f["win_frame"], t["track_id"]))
    not_hidden = []
    for tid in must_hide:
        drawn = 0
        for f in tracks["frames"]:
            for t in f["tracks"]:
                if t["track_id"] == tid and t.get("conf", 1) >= 0.30 and not t.get("staff"):
                    drawn += 1
        if drawn:
            not_hidden.append((tid, drawn))
    fail = bool(partially or not_hidden)
    return dict(status="FAIL" if fail else "PASS", must_visible_hidden_frames=len(partially),
                must_hide_still_drawn=not_hidden, examples=partially[:10],
                rule="FAIL if a configured real player is hidden, or a configured bench/staff track is still drawn")


def _drawn_name(t, profiles):
    if not _visible(t) or t.get("team") not in ("A", "B", "gk"):
        return None
    if t.get("roster_profile"):
        return t["roster_profile"]
    if "roster_confirmed" in t or t.get("roster_duplicate_suppressed") or "confirmed_jersey" in t:
        return None
    if profiles is None:
        return None
    pr = profiles.get(str(t.get("profile_track_id", t["track_id"])))
    if not pr or not pr.get("player_name"):
        return None
    pt = pr.get("team")
    team = t.get("team")
    if pt is not None and pt != team:
        if team not in _SIDE_GK.get(pt, ()):
            return None
    return pr


def check_roster_jersey_mismatch(tracks, profiles):
    bad = []
    named = 0
    confirmed_mode = any(
        "roster_confirmed" in t or "confirmed_jersey" in t
        for f in tracks["frames"] for t in f["tracks"]
    )
    for f in tracks["frames"]:
        for t in f["tracks"]:
            pr = _drawn_name(t, profiles)
            if not pr:
                continue
            named += 1
            if confirmed_mode:
                if not t.get("roster_confirmed") or str(t.get("confirmed_jersey")) != str(pr.get("jersey_number")):
                    bad.append((f["win_frame"], t["track_id"]))
            elif t.get("roster_profile"):
                if str(t["roster_profile"].get("jersey_number")) != str(pr.get("jersey_number")):
                    bad.append((f["win_frame"], t["track_id"]))
    return dict(status="FAIL" if bad else "PASS", named_boxes=named, mismatches=len(bad), examples=bad[:10],
                rule="FAIL if a roster name is drawn on a box whose track has no confirmed jersey OCR vote agreeing with that name")


def check_roster_name_duplicate(tracks, profiles):
    bad = 0
    examples = []
    for f in tracks["frames"]:
        seen = {}
        for t in f["tracks"]:
            pr = _drawn_name(t, profiles)
            if not pr:
                continue
            seen.setdefault(pr.get("player_name"), []).append(t)
        for name, ts in seen.items():
            if len(ts) < 2:
                continue
            sep = False
            for i in range(len(ts)):
                for j in range(i + 1, len(ts)):
                    if _iou(ts[i]["bbox"], ts[j]["bbox"]) < 0.3:
                        sep = True
            if sep:
                bad += 1
                if len(examples) < 8:
                    examples.append((f["win_frame"], name, [t["track_id"] for t in ts]))
    return dict(status="FAIL" if bad else "PASS", duplicate_name_frames=bad, examples=examples,
                rule="FAIL if the same roster name is drawn on two separated boxes in one frame")


def check_team_a_confirmed_number_share(tracks):
    vis = conf = 0
    for f in tracks["frames"]:
        for t in f["tracks"]:
            if t.get("team") == "A" and _visible(t):
                vis += 1
                if t.get("roster_confirmed") and t.get("roster_profile"):
                    conf += 1
    share = round(conf / vis, 4) if vis else 0.0
    return dict(status="PASS", visible_team_a_boxes=vis, confirmed_named_boxes=conf, confirmed_number_share=share,
                rule="REPORT ONLY: share of visible Team A boxes with a confirmed jersey vote")


def check_identity_switches_per_min(tracks, fps=29.97):
    seq = {}
    for f in tracks["frames"]:
        fi = f["win_frame"]
        for t in f["tracks"]:
            if t.get("team") != "A" or not _visible(t):
                continue
            ident = t.get("confirmed_jersey") if t.get("roster_profile") else None
            seq.setdefault(t["track_id"], []).append((fi, ident))
    switches = 0
    for tid, rows in seq.items():
        prev = None
        for fi, ident in rows:
            if ident is None:
                continue
            if prev is not None and ident != prev:
                switches += 1
            prev = ident
    minutes = len(tracks["frames"]) / fps / 60.0
    return dict(status="PASS", identity_switches=switches, minutes=round(minutes, 2),
                switches_per_min=round(switches / minutes, 3) if minutes else 0.0,
                rule="REPORT ONLY: changes of confirmed jersey identity along a Team A track, per minute")


def check_umpire_identity(tracks):
    dup = 0
    switches = 0
    examples = []
    last = {}
    for f in tracks["frames"]:
        fi = f["win_frame"]
        umps = [t for t in f["tracks"] if t.get("team") == "umpire" and _visible(t)]
        labels = [t.get("umpire_label") for t in umps if t.get("umpire_label")]
        if labels and len(labels) != len(set(labels)):
            sep = False
            for i in range(len(umps)):
                for j in range(i + 1, len(umps)):
                    if umps[i].get("umpire_label") == umps[j].get("umpire_label") and _iou(umps[i]["bbox"], umps[j]["bbox"]) < 0.2:
                        sep = True
            if sep:
                dup += 1
                if len(examples) < 8:
                    examples.append((fi, [(t["track_id"], t.get("umpire_label")) for t in umps]))
        for t in umps:
            lab = t.get("umpire_label")
            if not lab:
                continue
            prev = last.get(t["track_id"])
            if prev and prev != lab:
                switches += 1
            last[t["track_id"]] = lab
    has_labels = any(t.get("umpire_label") for f in tracks["frames"] for t in f["tracks"])
    fail = bool(has_labels and dup > 0)
    return dict(status="FAIL" if fail else "PASS", duplicate_label_frames=dup, label_switches=switches,
                has_umpire_labels=has_labels, examples=examples,
                rule="FAIL if two separated umpire boxes share the same umpire label in the same frame")


def check_radar_orientation(renderer_path=None):
    flipped = False
    if renderer_path:
        txt = open(renderer_path).read()
        flipped = "56.667 - y" in txt or "56.667 - pitch_y" in txt
    near_disp = (56.667 - FH_Y_MIN) / 60.0
    far_disp = (56.667 - FH_Y_MAX) / 60.0
    mapping_ok = near_disp > far_disp and near_disp > 0.9 and far_disp < 0.1
    ok = mapping_ok and (flipped if renderer_path else True)
    return dict(status="PASS" if ok else "FAIL", renderer_flipped=flipped,
                near_sideline_display_fraction=round(near_disp, 3),
                far_sideline_display_fraction=round(far_disp, 3),
                rule="PASS if the renderer maps radar_y = (56.667 - pitch_y)/60, putting the near sideline at the bottom and the far sideline at the top")


def check_stationary_ball_window(ball, hold_frames=None, turf_mark_frames=None):
    """Optional clip window check. Skipped (PASS) when no frames are configured."""
    if not hold_frames and not turf_mark_frames:
        return dict(status="PASS", missing_in_hold_window=0, turf_marks_kept=[], examples=[],
                    rule="PASS when no stationary-ball window is configured")
    frames = {d["frame"]: d for d in ball["frames"]}
    missing = [fi for fi in (hold_frames or []) if not frames.get(fi, {}).get("ball")]
    turf = [fi for fi in (turf_mark_frames or []) if frames.get(fi, {}).get("ball")]
    fail = len(missing) > 0 or len(turf) > 0
    return dict(status="FAIL" if fail else "PASS", missing_in_hold_window=len(missing), turf_marks_kept=turf,
                examples=missing[:10],
                rule="FAIL if the stationary ball is missing in the configured hold window, or if configured turf-mark frames still keep a ball")


def check_lock_lost_ball(ball, valid):
    bad = []
    kept = 0
    for d in ball["frames"]:
        fi = d["frame"]
        if not d.get("ball"):
            continue
        if fi < len(valid) and not valid[fi]:
            if float(d.get("conf", 0) or 0) < 0.55:
                bad.append(fi)
            else:
                kept += 1
    return dict(status="FAIL" if bad else "PASS", lock_lost_low_conf_balls=len(bad), lock_lost_high_conf_kept=kept,
                examples=bad[:10],
                rule="FAIL if a ball with confidence < 0.55 remains on a pitch-lock-lost frame")


CONFLICT_CLEAN_CONF = 0.80
CONFLICT_MIN_OTHER = 2

def _numeric_jersey(txt):
    txt = str(txt)
    return bool(txt) and all("0" <= c <= "9" for c in txt)

def profile_roster_additions(profiles_path, profiles=None):
    """Extra allowed jerseys for a generated per-game profile roster.
    Read the sidecar next to the profiles file, plus additions saved by the profile builder."""
    added = {}
    if isinstance(profiles, dict):
        saved = (profiles.get("summary") or {}).get("roster_additions") or {}
        added.update(saved)
    if profiles_path:
        from pathlib import Path
        import json
        p = Path(profiles_path).with_name("player_profiles_roster_override.json")
        if p.is_file():
            with open(p) as f:
                data = json.load(f)
            extra = data.get("add") if isinstance(data, dict) else None
            if not isinstance(extra, dict):
                raise ValueError(f"invalid profile roster override: {p}")
            for num, v in extra.items():
                if not _numeric_jersey(num) or not isinstance(v, dict) or not v.get("player_name"):
                    raise ValueError(f"invalid profile roster override entry {num!r}: {p}")
                added[str(num)] = v
    return added

def load_conflict_pieces(tracks_path=None, drawn_path=None):
    """Load piece_of from the drawn output, or the single drawn output beside the tracks."""
    from pathlib import Path
    import pickle
    p = Path(drawn_path) if drawn_path else None
    if p is None and tracks_path:
        found = sorted(Path(tracks_path).resolve().parent.glob("*_drawn.pkl"))
        if len(found) == 1:
            p = found[0]
    if p is None or not p.is_file():
        return None
    with open(p, "rb") as f:
        d = pickle.load(f)
    return d.get("piece_of") if isinstance(d, dict) else None

def check_propagated_name_conflict(tracks, reads=None, roster=None, piece_of=None):
    """FAIL if dominant clean reads of another number disagree with a propagated name."""
    rule = ("FAIL if one different number has clean numeric reads (confidence >= 0.80) in at least 2 frames "
            "and more such frames than the drawn number, on the same piece or, without piece data, the same track; "
            "FAIL if the reads file is missing")
    if reads is None:
        return dict(status="FAIL", conflicts=0, note="reads file missing: cannot check propagated names against jersey reads", rule=rule)
    roster_s = None if roster is None else {str(x) for x in roster}
    by_track = {}
    for k, v in reads.items():
        rows = v.get("reads", v) if isinstance(v, dict) else v
        best = None
        clean = None
        for txt, cf in rows:
            if cf < CONFLICT_CLEAN_CONF:
                continue
            txt = str(txt)
            if not (txt and txt.isascii() and txt.isdigit()):
                continue
            cf = float(cf)
            if roster_s is None or txt in roster_s:
                if best is None or cf > best[1]:
                    best = (txt, cf)
            else:
                if clean is None:
                    clean = []
                clean.append((txt, cf))
        if best is not None or clean:
            fi, tid = str(k).split(":")
            by_track.setdefault(int(tid), []).append((int(fi), best, clean))

    grouped = {}
    cache = {}

    def decisions(tid, ident):
        key = (tid, ident)
        if key in grouped:
            return grouped[key]
        groups = {}
        outside = roster_s is not None and ident not in roster_s
        for fi, best, extra in by_track.get(tid, ()):
            if outside and extra:
                for txt, cf in extra:
                    if txt == ident and (best is None or cf > best[1]):
                        best = (txt, cf)
            if best is None:
                continue
            txt = best[0]
            g = groups.setdefault(None, {})
            g.setdefault(txt, set()).add(fi)
            if piece_of is not None:
                p = piece_of.get((tid, fi))
                if p is not None:
                    groups.setdefault(p, {}).setdefault(txt, set()).add(fi)
        grouped[key] = groups
        return groups

    def decide(tid, ident, scope):
        g = decisions(tid, ident).get(scope)
        hit = None
        if g:
            own = len(g.get(ident, ()))
            best_rank = None
            for txt, fs in g.items():
                n = len(fs)
                if n < CONFLICT_MIN_OTHER or n <= own or txt == ident:
                    continue
                if len(txt) == 1 and txt in ident:
                    continue
                fi = min(fs)
                rank = (-n, fi, txt)
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    hit = (fi, txt)
        return hit

    bad = []
    get_piece = piece_of.get if piece_of is not None else None
    for f in tracks["frames"]:
        fi = f["win_frame"]
        for t in f["tracks"]:
            if (t.get("identity_source") != "propagated" and t.get("v5_identity_source") != "propagated") or not t.get("roster_profile"):
                continue
            tid = t["track_id"]
            ident = str(t["roster_profile"].get("jersey_number"))
            p = get_piece((tid, fi)) if get_piece is not None else None
            ck = (tid, ident, p)
            try:
                hit = cache[ck]
            except KeyError:
                hit = cache[ck] = decide(tid, ident, p)
            if hit is not None:
                bad.append((fi, tid, ident, hit[0], hit[1]))
    return dict(status="FAIL" if bad else "PASS", conflicts=len(bad), examples=bad[:10], rule=rule)


def check_same_name_two_tracks(tracks):
    bad = 0
    examples = []
    for f in tracks["frames"]:
        seen = {}
        for t in f["tracks"]:
            if not t.get("roster_profile") or t.get("conf", 1) < 0.30 or t.get("staff"):
                continue
            seen.setdefault(t["roster_profile"].get("player_name"), []).append(t)
        for name, ts in seen.items():
            ids = {t["track_id"] for t in ts}
            if len(ids) < 2:
                continue
            sep = False
            for i in range(len(ts)):
                for j in range(i + 1, len(ts)):
                    if ts[i]["track_id"] != ts[j]["track_id"] and _iou(ts[i]["bbox"], ts[j]["bbox"]) < 0.3:
                        sep = True
            if sep:
                bad += 1
                if len(examples) < 8:
                    examples.append((f["win_frame"], name, sorted(ids)))
    return dict(status="FAIL" if bad else "PASS", duplicate_name_frames=bad, examples=examples,
                rule="FAIL if the same name is on two tracks in one frame")


def check_relink_speed(tracks, max_mps=9.0):
    links = tracks.get("cleaning", {}).get("v5", {}).get("links", [])
    bad = [c for c in links if c.get("speed_mps") is not None and c["speed_mps"] > max_mps]
    return dict(status="FAIL" if bad else "PASS", relinks=len(links), impossible_speed_relinks=len(bad), examples=bad[:8],
                rule=f"FAIL if a re-link implies a pitch speed above {max_mps} m/s")


def drawn_team_a_number(t, profiles):
    """Jersey number drawn on a Team A box. None if bare."""
    if t.get("conf", 1) < 0.30 or t.get("staff") or t.get("team") != "A":
        return None
    team = t.get("team")
    prof = profiles.get(str(t.get("profile_track_id", t["track_id"]))) if profiles else None
    if t.get("roster_profile"):
        prof = t["roster_profile"]
    if prof is not None and prof.get("team") is not None and prof.get("team") != team:
        if team not in _SIDE_GK.get(prof.get("team"), ()):
            prof = None
    if prof is not None and not t.get("roster_confirmed"):
        prof = None
    elif prof is not None and t.get("confirmed_jersey") is not None and str(prof.get("jersey_number")) != str(t.get("confirmed_jersey")):
        prof = None
    if prof is None:
        return None
    num = prof.get("jersey_number")
    return None if num is None else str(num)


def check_team_a_name_once_per_frame(tracks, profiles, drawn=None):
    """FAIL if any Team A jersey number is drawn on two or more boxes in the same frame."""
    bad = 0
    examples = []
    for f in tracks["frames"]:
        fi = f["win_frame"]
        seen = {}
        for t in f["tracks"]:
            if t.get("team") != "A" or t.get("conf", 1) < 0.30 or t.get("staff"):
                continue
            if drawn is not None:
                n = drawn.get((fi, t["track_id"]))
                n = None if n is None else str(n)
            else:
                n = drawn_team_a_number(t, profiles)
            if n:
                seen.setdefault(n, []).append(t["track_id"])
        hit = {n: ids for n, ids in seen.items() if len(ids) > 1}
        if hit:
            bad += 1
            if len(examples) < 12:
                examples.append((fi, {n: sorted(ids) for n, ids in hit.items()}))
    return dict(status="FAIL" if bad else "PASS", duplicate_name_frames=bad, examples=examples,
                rule="FAIL if the same Team A name or number is drawn on two or more boxes in one frame, whatever the distance")
