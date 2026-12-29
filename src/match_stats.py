#!/usr/bin/env python3
"""Match statistics engine and pitch visualiser for broadcast field hockey tracking.

python src/match_stats.py \
    --tracks tracks_stitched.json \
    --homography pitch_H.npz \
    --ball ball_final.json \
    --out match_stats.json \
    [--player-profiles player_profiles.json] \
    [--out-heatmaps-png team_heatmaps.png] \
    [--out-territory-png ball_territory.png] \
    [--fps 29.97] [--team-a-label "Team A"] [--team-b-label "Team B"]

Computes honest, homography-grounded match metrics on a 100 x 60 yd field hockey pitch:
  - Ball coverage and confidence (real detections, interpolated frames, missing frames)
  - Territory split (Left 25 / Midfield / Right 25) from both tracked ball and outfield centroid
  - Automatic defending-side inference from goalkeeper and outfield pitch-x positions
  - Defensive line height (median deepest outfield player and team centroid)
  - Shooting-circle entries (16-yd D) with exit-cooldown hysteresis
  - Possession share, same-team passes, and cross-team turnovers with temporal hold smoothing
  - Named player stats (active time, pitch distance with jump-outlier filtering, speed,
    attacking-half share, and ball-proximity touches) from player_profiles.json
"""
import argparse
import json
import math
import time
from collections import defaultdict

import numpy as np

from ball_homography import load_homography
import safe_output

PITCH_LENGTH_YD = 100.0
PITCH_WIDTH_YD = 60.0
ZONE_25_YD = 25.0
CIRCLE_RADIUS_YD = 16.0
GOAL_HALF_WIDTH_YD = 2.0


def is_in_shooting_circle(px, py, side, pitch_length=PITCH_LENGTH_YD,
                          goal_center_y=None, circle_radius=CIRCLE_RADIUS_YD,
                          goal_half_w=GOAL_HALF_WIDTH_YD):
    """Return True if (px, py) lies inside the regulation 16-yd shooting circle (D)."""
    if goal_center_y is None:
        goal_center_y = PITCH_WIDTH_YD / 2.0
    if side == "left":
        if px < -0.5 or px > circle_radius + 0.5:
            return False
        dx = max(0.0, px)
    elif side == "right":
        if px > pitch_length + 0.5 or px < pitch_length - circle_radius - 0.5:
            return False
        dx = max(0.0, pitch_length - px)
    else:
        raise ValueError(f"Unknown side: {side}")
    dy = max(0.0, abs(py - goal_center_y) - goal_half_w)
    return math.hypot(dx, dy) <= circle_radius


def classify_territory_zone(px, pitch_length=PITCH_LENGTH_YD, zone_25=ZONE_25_YD):
    """Classify pitch x into left_25, midfield, or right_25."""
    if px < zone_25:
        return "left_25"
    if px > pitch_length - zone_25:
        return "right_25"
    return "midfield"


def _foot_point(bbox):
    x1, y1, x2, y2 = bbox
    return (0.5 * (float(x1) + float(x2)), float(y2))


def _in_pitch_bounds(px, py, pitch_length=PITCH_LENGTH_YD, pitch_width=PITCH_WIDTH_YD, margin=8.0):
    return (-margin <= px <= pitch_length + margin) and (-margin <= py <= pitch_width + margin)


def infer_defending_sides(gk_samples, outfield_x_by_frame, pitch_length=PITCH_LENGTH_YD):
    """Infer which goal (left or right) Team A and Team B defend.

    Priority:
      1. Goalkeeper tracks with an explicit team (A or B).
      2. Pairwise frame comparison of Team A vs Team B deepest/median outfield x
         (the team consistently closer to x=0 defends left), corroborated by GK presence.
      3. Fallback: Team A defends left, Team B defends right.
    """
    half_x = 0.5 * pitch_length
    gk_team_xs = {"A": [], "B": []}
    all_gk_xs = []
    for sample in gk_samples:
        px = sample["x"]
        all_gk_xs.append(px)
        t = sample.get("team")
        if t in ("A", "B"):
            gk_team_xs[t].append(px)

    if gk_team_xs["A"] or gk_team_xs["B"]:
        if gk_team_xs["A"] and gk_team_xs["B"]:
            med_a = float(np.median(gk_team_xs["A"]))
            med_b = float(np.median(gk_team_xs["B"]))
            if abs(med_a - med_b) >= 10.0:
                a_side = "left" if med_a < med_b else "right"
                b_side = "right" if a_side == "left" else "left"
                return {
                    "A": a_side,
                    "B": b_side,
                    "method": "gk_team_positions",
                    "gk_median_x": {"A": round(med_a, 2), "B": round(med_b, 2)},
                }
        elif gk_team_xs["A"]:
            med_a = float(np.median(gk_team_xs["A"]))
            a_side = "left" if med_a < half_x else "right"
            return {
                "A": a_side,
                "B": "right" if a_side == "left" else "left",
                "method": "gk_team_a_position",
                "gk_median_x": {"A": round(med_a, 2)},
            }
        else:
            med_b = float(np.median(gk_team_xs["B"]))
            b_side = "left" if med_b < half_x else "right"
            return {
                "A": "right" if b_side == "left" else "left",
                "B": b_side,
                "method": "gk_team_b_position",
                "gk_median_x": {"B": round(med_b, 2)},
            }

    a_left_votes = 0
    b_left_votes = 0
    for xs_a, xs_b in outfield_x_by_frame:
        if not xs_a or not xs_b:
            continue
        min_a, med_a = min(xs_a), float(np.median(xs_a))
        min_b, med_b = min(xs_b), float(np.median(xs_b))
        score_a_left = (1 if min_a < min_b - 1.0 else 0) + (1 if med_a < med_b - 1.0 else 0)
        score_b_left = (1 if min_b < min_a - 1.0 else 0) + (1 if med_b < med_a - 1.0 else 0)
        if score_a_left > score_b_left:
            a_left_votes += 1
        elif score_b_left > score_a_left:
            b_left_votes += 1

    total_votes = a_left_votes + b_left_votes
    if total_votes >= 10:
        a_side = "left" if a_left_votes >= b_left_votes else "right"
        b_side = "right" if a_side == "left" else "left"
        return {
            "A": a_side,
            "B": b_side,
            "method": "outfield_positioning" + ("_with_gk" if all_gk_xs else ""),
            "votes": {"A_left": a_left_votes, "B_left": b_left_votes},
            "gk_detected_frames": len(all_gk_xs),
        }

    return {
        "A": "left",
        "B": "right",
        "method": "default_fallback",
        "gk_detected_frames": len(all_gk_xs),
    }


def count_circle_entries(in_circle_frames, total_frames, cooldown_frames):
    """Count distinct entries into a shooting circle with exit-cooldown hysteresis.

    A new entry is counted only when the subject has been outside the circle for at
    least cooldown_frames consecutive frames since the last frame spent inside.
    Returns (count, entry_frames_list).
    """
    in_set = set(in_circle_frames)
    entries = []
    outside_streak = cooldown_frames
    currently_inside = False

    for f in range(total_frames):
        if f in in_set:
            if not currently_inside and outside_streak >= cooldown_frames:
                entries.append(f)
            currently_inside = True
            outside_streak = 0
        else:
            currently_inside = False
            outside_streak += 1
    return len(entries), entries


def compute_possession_and_events(raw_attributions, min_hold_frames=9, track_identity_map=None):
    """Smooth raw per-frame ball proximity attributions into possession, passes, and turnovers.

    Args:
        raw_attributions: list of (frame_idx, team_or_None, track_id_or_None) ordered by frame_idx.
        min_hold_frames: minimum consecutive attributed frames required to confirm
            a possession switch or a same-team pass.
        track_identity_map: optional dict mapping str(track_id) -> canonical player key
            so two track IDs belonging to the same identified player do not count as a pass.
    """
    min_hold = max(1, int(min_hold_frames))
    id_map = track_identity_map or {}

    def _canon(tid):
        if tid is None:
            return None
        return id_map.get(str(tid), f"track:{tid}")

    confirmed_team = None
    confirmed_player = None
    pending_team = None
    pending_team_count = 0
    pending_player = None
    pending_player_count = 0

    poss_frames = {"A": 0, "B": 0}
    passes = {"A": 0, "B": 0}
    turnovers = {"A_to_B": 0, "B_to_A": 0}
    attributed_frames = 0
    confirmed_per_frame = []

    for frame_idx, team, tid in raw_attributions:
        if team not in ("A", "B"):
            confirmed_per_frame.append(None)
            continue

        attributed_frames += 1
        player_key = _canon(tid)

        if confirmed_team is None:
            if pending_team == team:
                pending_team_count += 1
            else:
                pending_team = team
                pending_team_count = 1
            if pending_team_count >= min_hold:
                confirmed_team = team
                confirmed_player = player_key
                pending_team = None
                pending_team_count = 0
                pending_player = None
                pending_player_count = 0
        elif team == confirmed_team:
            pending_team = None
            pending_team_count = 0
            if player_key is not None and confirmed_player is not None and player_key != confirmed_player:
                if pending_player == player_key:
                    pending_player_count += 1
                else:
                    pending_player = player_key
                    pending_player_count = 1
                if pending_player_count >= min_hold:
                    passes[confirmed_team] += 1
                    confirmed_player = player_key
                    pending_player = None
                    pending_player_count = 0
            else:
                pending_player = None
                pending_player_count = 0
                if confirmed_player is None:
                    confirmed_player = player_key
        else:
            if pending_team == team:
                pending_team_count += 1
            else:
                pending_team = team
                pending_team_count = 1
            if pending_team_count >= min_hold:
                if confirmed_team == "A" and team == "B":
                    turnovers["A_to_B"] += 1
                elif confirmed_team == "B" and team == "A":
                    turnovers["B_to_A"] += 1
                confirmed_team = team
                confirmed_player = player_key
                pending_team = None
                pending_team_count = 0
                pending_player = None
                pending_player_count = 0

        if confirmed_team in ("A", "B"):
            poss_frames[confirmed_team] += 1
            confirmed_per_frame.append(confirmed_team)
        else:
            confirmed_per_frame.append(None)

    total_conf = poss_frames["A"] + poss_frames["B"]
    pct_a = round(100.0 * poss_frames["A"] / total_conf, 1) if total_conf else 0.0
    pct_b = round(100.0 * poss_frames["B"] / total_conf, 1) if total_conf else 0.0

    return {
        "attributed_frames": attributed_frames,
        "confirmed_frames": total_conf,
        "team_a_frames": poss_frames["A"],
        "team_b_frames": poss_frames["B"],
        "team_a_pct": pct_a,
        "team_b_pct": pct_b,
        "passes": passes,
        "total_passes": passes["A"] + passes["B"],
        "turnovers": turnovers,
        "total_turnovers": turnovers["A_to_B"] + turnovers["B_to_A"],
        "confirmed_per_frame": confirmed_per_frame,
    }


def compute_named_player_stats(player_observations, defending_side, fps=29.97,
                               pitch_length=PITCH_LENGTH_YD, max_speed_yd_s=12.0,
                               touch_cooldown_s=1.0):
    """Aggregate per-player distance, speed, attacking-half share, and touches."""
    half_x = 0.5 * pitch_length
    touch_cooldown_frames = max(1, int(round(touch_cooldown_s * fps)))
    results = []

    for key, obs in player_observations.items():
        frames_seen = obs["frames_seen"]
        active_frames = len(frames_seen)
        active_time_s = round(active_frames / float(fps), 2)

        by_frame = defaultdict(list)
        for fi, px, py in obs["pitch_samples"]:
            by_frame[fi].append((px, py))
        ordered = sorted(
            (fi, float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])))
            for fi, pts in by_frame.items()
        )

        total_dist_yd = 0.0
        speeds = []
        outlier_steps = 0
        max_dt_frames = max(1, int(round(1.0 * fps)))

        for idx in range(1, len(ordered)):
            f0, x0, y0 = ordered[idx - 1]
            f1, x1, y1 = ordered[idx]
            df = f1 - f0
            if df <= 0 or df > max_dt_frames:
                continue
            dt = df / float(fps)
            d = math.hypot(x1 - x0, y1 - y0)
            spd = d / dt
            if spd > max_speed_yd_s:
                outlier_steps += 1
                continue
            total_dist_yd += d
            speeds.append(spd)

        team = obs["team"]
        def_side = defending_side.get(team, "left")
        att_frames = 0
        for _, px, _ in ordered:
            if (def_side == "left" and px > half_x) or (def_side == "right" and px < half_x):
                att_frames += 1
        att_half_pct = round(100.0 * att_frames / len(ordered), 1) if ordered else 0.0

        touch_frames = sorted(set(obs["touch_frames"]))
        touches = 0
        last_touch_f = -10**9
        for tf in touch_frames:
            if tf - last_touch_f >= touch_cooldown_frames:
                touches += 1
                last_touch_f = tf

        avg_spd = round(float(np.mean(speeds)), 2) if speeds else 0.0
        p95_spd = round(float(np.percentile(speeds, 95)), 2) if speeds else 0.0

        results.append({
            "player_key": key,
            "jersey_number": obs["jersey_number"],
            "player_name": obs["player_name"],
            "team": team,
            "track_ids": sorted(obs["track_ids"]),
            "active_frames": active_frames,
            "active_time_s": active_time_s,
            "homography_frames": len(ordered),
            "distance_yd": round(total_dist_yd, 1),
            "avg_speed_yd_s": avg_spd,
            "p95_speed_yd_s": p95_spd,
            "attacking_half_pct": att_half_pct,
            "ball_touches": touches,
            "outlier_steps_filtered": outlier_steps,
        })

    results.sort(key=lambda r: (-r["active_time_s"], str(r["jersey_number"] or "")))
    return results


def compute_match_stats(tracks_data, homography, ball_data, player_profiles=None,
                        fps=29.97, team_a_label="Team A", team_b_label="Team B",
                        pitch_length=PITCH_LENGTH_YD, pitch_width=PITCH_WIDTH_YD,
                        goal_center_y=None, min_conf=0.30,
                        possession_radius_yd=3.5, possession_hold_s=0.30,
                        circle_cooldown_s=1.5, max_player_speed_yd_s=12.0,
                        collect_spatial=False):
    """Compute complete match statistics and per-frame cumulative HUD timeline."""
    t0 = time.perf_counter()
    if goal_center_y is None:
        goal_center_y = pitch_width / 2.0

    track_frames = {int(f["win_frame"]): f.get("tracks", []) for f in tracks_data.get("frames", [])}
    ball_frames = {int(f["frame"]): f for f in ball_data.get("frames", [])}

    max_track_f = max(track_frames.keys()) + 1 if track_frames else 0
    max_ball_f = max(ball_frames.keys()) + 1 if ball_frames else 0
    total_frames = max(max_track_f, max_ball_f, len(homography))

    profiles_map = {}
    if player_profiles:
        raw_p = player_profiles.get("tracks", player_profiles) if isinstance(player_profiles, dict) else {}
        profiles_map = {str(k): v for k, v in raw_p.items() if isinstance(v, dict)}

    track_identity_map = {}
    player_obs = {}
    for tid_str, prof in profiles_map.items():
        num = prof.get("jersey_number")
        name = prof.get("player_name")
        if num is None and not name:
            continue
        team = prof.get("team", "A")
        pkey = f"{team}#{num or ''}:{name or ''}"
        track_identity_map[tid_str] = pkey
        if pkey not in player_obs:
            player_obs[pkey] = {
                "jersey_number": str(num) if num is not None else None,
                "player_name": name,
                "team": team,
                "track_ids": set(),
                "frames_seen": set(),
                "pitch_samples": [],
                "touch_frames": [],
            }

    real_ball_frames = 0
    interp_ball_frames = 0
    roi_recovered_frames = 0
    homography_valid_frames = 0

    gk_samples = []
    outfield_x_by_frame = []
    per_frame_outfield = {}
    per_frame_ball_pitch = {}

    spatial_a = [] if collect_spatial else None
    spatial_b = [] if collect_spatial else None
    spatial_ball = [] if collect_spatial else None

    for fi in range(total_frames):
        h_ok = homography.is_valid(fi)
        if h_ok:
            homography_valid_frames += 1

        b_entry = ball_frames.get(fi)
        b_pt = b_entry.get("ball") if b_entry else None
        ball_pitch = None
        if b_pt is not None:
            if b_entry.get("interpolated", False):
                interp_ball_frames += 1
            else:
                real_ball_frames += 1
            if b_entry.get("roi_recovered", False):
                roi_recovered_frames += 1
            if h_ok:
                bp = homography.img_to_pitch(fi, float(b_pt[0]), float(b_pt[1]))
                if bp is not None and _in_pitch_bounds(bp[0], bp[1], pitch_length, pitch_width):
                    ball_pitch = bp
                    per_frame_ball_pitch[fi] = bp
                    if collect_spatial:
                        spatial_ball.append(bp)

        rows = track_frames.get(fi, [])
        xs_a, xs_b = [], []
        outfield_list = []
        for tr in rows:
            if tr.get("conf", 1.0) < min_conf:
                continue
            tid = tr.get("track_id")
            team = tr.get("team", "B")
            tid_str = str(tid)
            pkey = track_identity_map.get(tid_str)
            if pkey is not None:
                player_obs[pkey]["track_ids"].add(int(tid))
                player_obs[pkey]["frames_seen"].add(fi)

            if not h_ok:
                continue
            fx, fy = _foot_point(tr["bbox"])
            pp = homography.img_to_pitch(fi, fx, fy)
            if pp is None or not _in_pitch_bounds(pp[0], pp[1], pitch_length, pitch_width):
                continue
            px, py = pp

            if pkey is not None:
                player_obs[pkey]["pitch_samples"].append((fi, px, py))
                if ball_pitch is not None:
                    if math.hypot(px - ball_pitch[0], py - ball_pitch[1]) <= possession_radius_yd:
                        player_obs[pkey]["touch_frames"].append(fi)

            if team == "gk":
                prof = profiles_map.get(tid_str, {})
                gk_team = tr.get("gk_team") or (prof.get("team") if prof.get("team") in ("A", "B") else None)
                gk_samples.append({"frame": fi, "x": px, "y": py, "team": gk_team})
            elif team in ("A", "B"):
                outfield_list.append((team, tid, px, py))
                if team == "A":
                    xs_a.append(px)
                    if collect_spatial:
                        spatial_a.append((px, py))
                else:
                    xs_b.append(px)
                    if collect_spatial:
                        spatial_b.append((px, py))

        if xs_a or xs_b:
            outfield_x_by_frame.append((xs_a, xs_b))
            per_frame_outfield[fi] = outfield_list

    defending_side = infer_defending_sides(gk_samples, outfield_x_by_frame, pitch_length=pitch_length)
    a_attacks_side = "right" if defending_side["A"] == "left" else "left"
    b_attacks_side = "right" if defending_side["B"] == "left" else "left"

    ball_zones = {"left_25": 0, "midfield": 0, "right_25": 0}
    centroid_zones = {"left_25": 0, "midfield": 0, "right_25": 0}
    def_line_a, def_line_b = [], []
    cent_a, cent_b = [], []

    ball_in_left_circle = []
    ball_in_right_circle = []
    att_a_in_circle = []
    att_b_in_circle = []
    raw_poss = []

    for fi in range(total_frames):
        bp = per_frame_ball_pitch.get(fi)
        outfield = per_frame_outfield.get(fi, [])

        if bp is not None:
            bx, by = bp
            ball_zones[classify_territory_zone(bx, pitch_length)] += 1
            if is_in_shooting_circle(bx, by, "left", pitch_length, goal_center_y):
                ball_in_left_circle.append(fi)
            if is_in_shooting_circle(bx, by, "right", pitch_length, goal_center_y):
                ball_in_right_circle.append(fi)

        if outfield:
            all_xs = [p[2] for p in outfield]
            centroid_zones[classify_territory_zone(float(np.mean(all_xs)), pitch_length)] += 1
            xs_a = [p[2] for p in outfield if p[0] == "A"]
            xs_b = [p[2] for p in outfield if p[0] == "B"]
            if xs_a:
                cent_a.append(float(np.mean(xs_a)))
                def_line_a.append(min(xs_a) if defending_side["A"] == "left" else max(xs_a))
            if xs_b:
                cent_b.append(float(np.mean(xs_b)))
                def_line_b.append(min(xs_b) if defending_side["B"] == "left" else max(xs_b))

            a_in = False
            b_in = False
            for team, _, px, py in outfield:
                if team == "A" and not a_in:
                    if is_in_shooting_circle(px, py, a_attacks_side, pitch_length, goal_center_y):
                        a_in = True
                elif team == "B" and not b_in:
                    if is_in_shooting_circle(px, py, b_attacks_side, pitch_length, goal_center_y):
                        b_in = True
            if a_in:
                att_a_in_circle.append(fi)
            if b_in:
                att_b_in_circle.append(fi)

        if bp is not None and outfield:
            bx, by = bp
            best_d = possession_radius_yd + 1.0
            best_team = None
            best_tid = None
            for team, tid, px, py in outfield:
                d = math.hypot(px - bx, py - by)
                if d < best_d:
                    best_d = d
                    best_team = team
                    best_tid = tid
            if best_d <= possession_radius_yd:
                raw_poss.append((fi, best_team, best_tid))
            else:
                raw_poss.append((fi, None, None))
        else:
            raw_poss.append((fi, None, None))

    cooldown_frames = max(1, int(round(circle_cooldown_s * fps)))
    n_ball_left, ball_left_frames = count_circle_entries(ball_in_left_circle, total_frames, cooldown_frames)
    n_ball_right, ball_right_frames = count_circle_entries(ball_in_right_circle, total_frames, cooldown_frames)
    n_att_a, _ = count_circle_entries(att_a_in_circle, total_frames, cooldown_frames)
    n_att_b, _ = count_circle_entries(att_b_in_circle, total_frames, cooldown_frames)

    ball_entries_a = n_ball_right if a_attacks_side == "right" else n_ball_left
    ball_entries_b = n_ball_left if a_attacks_side == "right" else n_ball_right
    ball_entry_frames_a = set(ball_right_frames if a_attacks_side == "right" else ball_left_frames)
    ball_entry_frames_b = set(ball_left_frames if a_attacks_side == "right" else ball_right_frames)

    min_hold_frames = max(1, int(round(possession_hold_s * fps)))
    poss_res = compute_possession_and_events(
        raw_poss, min_hold_frames=min_hold_frames, track_identity_map=track_identity_map
    )
    confirmed_per_frame = poss_res.pop("confirmed_per_frame")

    named_players = compute_named_player_stats(
        player_obs,
        defending_side=defending_side,
        fps=fps,
        pitch_length=pitch_length,
        max_speed_yd_s=max_player_speed_yd_s,
    )

    def _zone_summary(zdict):
        tot = sum(zdict.values())
        left_pct = round(100.0 * zdict["left_25"] / tot, 1) if tot else 0.0
        mid_pct = round(100.0 * zdict["midfield"] / tot, 1) if tot else 0.0
        right_pct = round(100.0 * zdict["right_25"] / tot, 1) if tot else 0.0
        a_att_pct = right_pct if a_attacks_side == "right" else left_pct
        b_att_pct = left_pct if a_attacks_side == "right" else right_pct
        return {
            "frames": tot,
            "left_25_frames": zdict["left_25"],
            "midfield_frames": zdict["midfield"],
            "right_25_frames": zdict["right_25"],
            "left_25_pct": left_pct,
            "midfield_pct": mid_pct,
            "right_25_pct": right_pct,
            "team_a_attacking_25_pct": a_att_pct,
            "team_b_attacking_25_pct": b_att_pct,
        }

    def _def_line_summary(deep_list, cent_list, def_side):
        if not deep_list:
            return {"frames_observed": 0}
        med_deep = float(np.median(deep_list))
        dist_own = med_deep if def_side == "left" else (pitch_length - med_deep)
        return {
            "frames_observed": len(deep_list),
            "median_deepest_x_yd": round(med_deep, 2),
            "median_distance_from_own_goal_yd": round(dist_own, 2),
            "median_centroid_x_yd": round(float(np.median(cent_list)), 2),
            "mean_centroid_x_yd": round(float(np.mean(cent_list)), 2),
        }

    tl_terr_a, tl_terr_b = [], []
    tl_poss_a, tl_poss_b = [], []
    tl_circ_a, tl_circ_b = [], []
    tl_ball_cov = []

    cum_half_a = 0
    cum_half_b = 0
    cum_poss_a = 0
    cum_poss_b = 0
    cum_circ_a = 0
    cum_circ_b = 0
    cum_ball_tracked = 0
    half_x = 0.5 * pitch_length

    for fi in range(total_frames):
        b_entry = ball_frames.get(fi)
        if b_entry and b_entry.get("ball") is not None:
            cum_ball_tracked += 1

        ref_x = None
        bp = per_frame_ball_pitch.get(fi)
        if bp is not None:
            ref_x = bp[0]
        else:
            outfield = per_frame_outfield.get(fi)
            if outfield:
                ref_x = float(np.mean([p[2] for p in outfield]))
        if ref_x is not None:
            in_a_att_half = (ref_x >= half_x) if a_attacks_side == "right" else (ref_x <= half_x)
            if in_a_att_half:
                cum_half_a += 1
            else:
                cum_half_b += 1

        ct = confirmed_per_frame[fi]
        if ct == "A":
            cum_poss_a += 1
        elif ct == "B":
            cum_poss_b += 1

        if fi in ball_entry_frames_a:
            cum_circ_a += 1
        if fi in ball_entry_frames_b:
            cum_circ_b += 1

        tot_h = cum_half_a + cum_half_b
        tl_terr_a.append(round(100.0 * cum_half_a / tot_h, 1) if tot_h else 50.0)
        tl_terr_b.append(round(100.0 * cum_half_b / tot_h, 1) if tot_h else 50.0)

        tot_p = cum_poss_a + cum_poss_b
        tl_poss_a.append(round(100.0 * cum_poss_a / tot_p, 1) if tot_p else 50.0)
        tl_poss_b.append(round(100.0 * cum_poss_b / tot_p, 1) if tot_p else 50.0)

        tl_circ_a.append(cum_circ_a)
        tl_circ_b.append(cum_circ_b)
        tl_ball_cov.append(round(100.0 * cum_ball_tracked / (fi + 1), 1))

    tracked_ball_frames = real_ball_frames + interp_ball_frames
    missing_ball_frames = max(0, total_frames - tracked_ball_frames)
    elapsed_s = time.perf_counter() - t0

    summary = {
        "labels": {"A": team_a_label, "B": team_b_label},
        "video": {
            "total_frames": total_frames,
            "fps": float(fps),
            "duration_s": round(total_frames / float(fps), 2),
            "pitch_length_yd": float(pitch_length),
            "pitch_width_yd": float(pitch_width),
            "goal_center_y_yd": round(float(goal_center_y), 4),
        },
        "ball_coverage": {
            "total_frames": total_frames,
            "real_ball_frames": real_ball_frames,
            "interpolated_ball_frames": interp_ball_frames,
            "roi_recovered_frames": roi_recovered_frames,
            "tracked_ball_frames": tracked_ball_frames,
            "missing_ball_frames": missing_ball_frames,
            "real_coverage_pct": round(100.0 * real_ball_frames / max(1, total_frames), 1),
            "total_coverage_pct": round(100.0 * tracked_ball_frames / max(1, total_frames), 1),
            "homography_valid_frames": homography_valid_frames,
            "homography_valid_pct": round(100.0 * homography_valid_frames / max(1, total_frames), 1),
        },
        "defending_side": defending_side,
        "territory": {
            "ball": _zone_summary(ball_zones),
            "outfield_centroid": _zone_summary(centroid_zones),
            "attacking_half_share_pct": {
                "A": tl_terr_a[-1] if tl_terr_a else 50.0,
                "B": tl_terr_b[-1] if tl_terr_b else 50.0,
            },
        },
        "defensive_line": {
            "A": _def_line_summary(def_line_a, cent_a, defending_side["A"]),
            "B": _def_line_summary(def_line_b, cent_b, defending_side["B"]),
        },
        "circle_entries": {
            "cooldown_s": float(circle_cooldown_s),
            "ball": {
                "left_circle": n_ball_left,
                "right_circle": n_ball_right,
                "team_a_attacking": ball_entries_a,
                "team_b_attacking": ball_entries_b,
            },
            "attacking_players": {
                "team_a_attacking": n_att_a,
                "team_b_attacking": n_att_b,
            },
        },
        "possession": {
            "proximity_radius_yd": float(possession_radius_yd),
            "min_hold_s": float(possession_hold_s),
            **poss_res,
            "attributed_pct_of_tracked_ball": round(
                100.0 * poss_res["attributed_frames"] / max(1, tracked_ball_frames), 1
            ),
        },
        "named_players": named_players,
        "runtime": {
            "total_s": round(elapsed_s, 3),
            "ms_per_frame": round(1000.0 * elapsed_s / max(1, total_frames), 3),
        },
        "timeline": {
            "terr_a_pct": tl_terr_a,
            "terr_b_pct": tl_terr_b,
            "poss_a_pct": tl_poss_a,
            "poss_b_pct": tl_poss_b,
            "circle_a": tl_circ_a,
            "circle_b": tl_circ_b,
            "ball_cov_pct": tl_ball_cov,
        },
    }

    if collect_spatial:
        return summary, {"A": spatial_a, "B": spatial_b, "ball": spatial_ball}
    return summary


def _draw_pitch(ax, pitch_length=PITCH_LENGTH_YD, pitch_width=PITCH_WIDTH_YD, goal_center_y=None):
    """Draw a regulation 100 x 60 yd field hockey pitch on a matplotlib Axes."""
    from matplotlib.patches import Arc, Rectangle

    if goal_center_y is None:
        goal_center_y = pitch_width / 2.0
    y_lo = goal_center_y - 0.5 * pitch_width
    y_hi = goal_center_y + 0.5 * pitch_width

    ax.set_facecolor("#1e5e32")
    lc = "white"
    lw = 1.6

    ax.add_patch(Rectangle((0, y_lo), pitch_length, pitch_width, fill=False, ec=lc, lw=lw + 0.4, zorder=4))
    for x in (ZONE_25_YD, 0.5 * pitch_length, pitch_length - ZONE_25_YD):
        ax.plot([x, x], [y_lo, y_hi], color=lc, lw=lw, zorder=4)

    r = CIRCLE_RADIUS_YD
    gw = GOAL_HALF_WIDTH_YD
    ax.add_patch(Arc((0, goal_center_y + gw), 2 * r, 2 * r, angle=0, theta1=0, theta2=90, color=lc, lw=lw, zorder=4))
    ax.add_patch(Arc((0, goal_center_y - gw), 2 * r, 2 * r, angle=0, theta1=270, theta2=360, color=lc, lw=lw, zorder=4))
    ax.plot([r, r], [goal_center_y - gw, goal_center_y + gw], color=lc, lw=lw, zorder=4)
    ax.add_patch(Rectangle((-2.0, goal_center_y - gw), 2.0, 2 * gw, fill=False, ec="#ffd166", lw=2.0, zorder=5))
    ax.scatter([7.0], [goal_center_y], color=lc, s=14, zorder=5)

    ax.add_patch(Arc((pitch_length, goal_center_y + gw), 2 * r, 2 * r, angle=0, theta1=90, theta2=180, color=lc, lw=lw, zorder=4))
    ax.add_patch(Arc((pitch_length, goal_center_y - gw), 2 * r, 2 * r, angle=0, theta1=180, theta2=270, color=lc, lw=lw, zorder=4))
    ax.plot([pitch_length - r, pitch_length - r], [goal_center_y - gw, goal_center_y + gw], color=lc, lw=lw, zorder=4)
    ax.add_patch(Rectangle((pitch_length, goal_center_y - gw), 2.0, 2 * gw, fill=False, ec="#ffd166", lw=2.0, zorder=5))
    ax.scatter([pitch_length - 7.0], [goal_center_y], color=lc, s=14, zorder=5)

    ax.set_xlim(-3.5, pitch_length + 3.5)
    ax.set_ylim(y_lo - 2.5, y_hi + 2.5)
    ax.set_aspect("equal")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([])
    ax.tick_params(colors="#d9e2ec", labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)


def render_heatmaps_png(stats, spatial, out_path):
    """Render Team A vs Team B outfield spatial heatmaps on regulation 100x60 yd pitches."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cv2

    pitch_len = stats["video"]["pitch_length_yd"]
    pitch_w = stats["video"]["pitch_width_yd"]
    gcy = stats["video"]["goal_center_y_yd"]
    y_lo = gcy - 0.5 * pitch_w
    y_hi = gcy + 0.5 * pitch_w
    labels = stats["labels"]
    def_side = stats["defending_side"]
    def_line = stats["defensive_line"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), facecolor="#0f172a")
    configs = [
        ("A", labels["A"], spatial.get("A", []), "Blues", "#60a5fa"),
        ("B", labels["B"], spatial.get("B", []), "Oranges", "#fb923c"),
    ]

    for ax, (code, label, pts, cmap, accent) in zip(axes, configs):
        _draw_pitch(ax, pitch_len, pitch_w, gcy)
        if pts:
            arr = np.asarray(pts, dtype=np.float64)
            H, _, _ = np.histogram2d(
                arr[:, 0], arr[:, 1],
                bins=[50, 30],
                range=[[0.0, pitch_len], [y_lo, y_hi]],
            )
            H = cv2.GaussianBlur(H.T.astype(np.float32), (0, 0), sigmaX=1.6, sigmaY=1.6)
            if H.max() > 0:
                H = H / H.max()
            ax.imshow(
                H,
                extent=[0.0, pitch_len, y_lo, y_hi],
                origin="lower",
                cmap=cmap,
                alpha=0.72,
                vmin=0.04,
                vmax=1.0,
                zorder=2,
            )

        dl = def_line.get(code, {})
        if dl.get("frames_observed", 0) > 0:
            dx = dl["median_deepest_x_yd"]
            cx = dl["median_centroid_x_yd"]
            ax.axvline(dx, color=accent, ls="--", lw=2.0, zorder=6, label=f"Def line ({dx:.1f} yd)")
            ax.axvline(cx, color="#fde047", ls=":", lw=2.0, zorder=6, label=f"Centroid ({cx:.1f} yd)")
            ax.legend(loc="upper right", fontsize=8.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="white")

        att_dir = "Right ->" if def_side[code] == "left" else "<- Left"
        ax.set_title(f"{label} Outfield Heatmap (Attacks {att_dir})", color="white", fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Pitch Length (yards)", color="#cbd5e1", fontsize=9.5)

    bc = stats["ball_coverage"]
    fig.suptitle(
        f"Match Spatial Heatmaps | {labels['A']} vs {labels['B']} | "
        f"Homography Valid: {bc['homography_valid_pct']:.1f}% ({bc['homography_valid_frames']}/{bc['total_frames']} frames)",
        color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    with safe_output.cli_open(out_path, "wb") as _fh:
        fig.savefig(_fh, format="png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_territory_png(stats, spatial, out_path):
    """Render ball pitch density, territory zones, possession, and circle entries PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cv2

    pitch_len = stats["video"]["pitch_length_yd"]
    pitch_w = stats["video"]["pitch_width_yd"]
    gcy = stats["video"]["goal_center_y_yd"]
    y_lo = gcy - 0.5 * pitch_w
    y_hi = gcy + 0.5 * pitch_w
    labels = stats["labels"]
    terr_b = stats["territory"]["ball"]
    terr_c = stats["territory"]["outfield_centroid"]
    poss = stats["possession"]
    circ = stats["circle_entries"]
    bc = stats["ball_coverage"]

    fig = plt.figure(figsize=(13.5, 8.2), facecolor="#0f172a")
    gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1.15], hspace=0.28)

    ax = fig.add_subplot(gs[0])
    _draw_pitch(ax, pitch_len, pitch_w, gcy)

    ball_pts = spatial.get("ball", [])
    if ball_pts:
        arr = np.asarray(ball_pts, dtype=np.float64)
        H, _, _ = np.histogram2d(
            arr[:, 0], arr[:, 1],
            bins=[50, 30],
            range=[[0.0, pitch_len], [y_lo, y_hi]],
        )
        H = cv2.GaussianBlur(H.T.astype(np.float32), (0, 0), sigmaX=1.6, sigmaY=1.6)
        if H.max() > 0:
            H = H / H.max()
        ax.imshow(
            H,
            extent=[0.0, pitch_len, y_lo, y_hi],
            origin="lower",
            cmap="YlOrRd",
            alpha=0.72,
            vmin=0.03,
            vmax=1.0,
            zorder=2,
        )

    zone_labels = [
        (12.5, f"Left 25\nBall: {terr_b['left_25_pct']:.1f}%\nOutfield: {terr_c['left_25_pct']:.1f}%"),
        (50.0, f"Midfield\nBall: {terr_b['midfield_pct']:.1f}%\nOutfield: {terr_c['midfield_pct']:.1f}%"),
        (87.5, f"Right 25\nBall: {terr_b['right_25_pct']:.1f}%\nOutfield: {terr_c['right_25_pct']:.1f}%"),
    ]
    for zx, ztxt in zone_labels:
        ax.text(
            zx, y_hi - 4.0, ztxt,
            ha="center", va="top", color="white", fontsize=9.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#64748b", alpha=0.82),
            zorder=7,
        )

    ax.set_title(
        f"Ball Pitch Density & Territory Zones | Ball Coverage: {bc['total_coverage_pct']:.1f}% "
        f"(Real: {bc['real_coverage_pct']:.1f}%, Interp: {bc['interpolated_ball_frames']} fr)",
        color="white", fontsize=12, fontweight="bold", pad=10,
    )
    ax.set_xlabel("Pitch Length (yards)", color="#cbd5e1", fontsize=9.5)

    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#1e293b")
    metrics = [
        ("Territory (Attacking Half)", stats["territory"]["attacking_half_share_pct"]["A"],
         stats["territory"]["attacking_half_share_pct"]["B"], "%"),
        ("Possession (Tracked Ball)", poss["team_a_pct"], poss["team_b_pct"], "%"),
        ("Circle Entries (Ball)", circ["ball"]["team_a_attacking"], circ["ball"]["team_b_attacking"], ""),
        ("Circle Entries (Players)", circ["attacking_players"]["team_a_attacking"],
         circ["attacking_players"]["team_b_attacking"], ""),
    ]
    y_pos = np.arange(len(metrics))[::-1]
    for y, (name, va, vb, unit) in zip(y_pos, metrics):
        tot = va + vb
        pa = (100.0 * va / tot) if tot > 0 else 50.0
        pb = 100.0 - pa
        ax2.barh(y, pa, color="#3b82f6", height=0.58, edgecolor="#0f172a")
        ax2.barh(y, pb, left=pa, color="#e2e8f0", height=0.58, edgecolor="#0f172a")
        txt_a = f"{labels['A']}: {va:.1f}{unit}" if unit else f"{labels['A']}: {int(va)}"
        txt_b = f"{labels['B']}: {vb:.1f}{unit}" if unit else f"{labels['B']}: {int(vb)}"
        ax2.text(2.0, y, txt_a, va="center", ha="left", color="white", fontsize=9.5, fontweight="bold")
        ax2.text(98.0, y, txt_b, va="center", ha="right", color="#0f172a", fontsize=9.5, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([m[0] for m in metrics], color="#f1f5f9", fontsize=10, fontweight="bold")
    ax2.set_xlim(0, 100)
    ax2.set_xticks([])
    ax2.set_title(
        f"Passes: {labels['A']} {poss['passes']['A']} / {labels['B']} {poss['passes']['B']}  |  "
        f"Turnovers: {poss['total_turnovers']}  |  "
        f"Attributed Ball Frames: {poss['attributed_frames']} ({poss['attributed_pct_of_tracked_ball']:.1f}% of tracked)",
        color="#cbd5e1", fontsize=10, pad=8,
    )
    for spine in ax2.spines.values():
        spine.set_visible(False)

    fig.suptitle(
        f"Match Territory & Ball Summary | {labels['A']} vs {labels['B']}",
        color="#f8fafc", fontsize=14, fontweight="bold", y=0.98,
    )
    plt.subplots_adjust(left=0.22, right=0.97, top=0.91, bottom=0.06)
    with safe_output.cli_open(out_path, "wb") as _fh:
        fig.savefig(_fh, format="png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", required=True, help="tracks_stitched.json")
    ap.add_argument("--homography", "--pitch-H", dest="homography", required=True, help="pitch_H.npz")
    ap.add_argument("--ball", required=True, help="ball_final.json")
    ap.add_argument("--player-profiles", "--player_profiles", dest="player_profiles", default=None,
                    help="optional player_profiles.json for named player stats")
    ap.add_argument("--out", required=True, help="output match_stats.json")
    ap.add_argument("--out-heatmaps-png", default=None, help="optional output PNG for team heatmaps")
    ap.add_argument("--out-territory-png", default=None, help="optional output PNG for ball/territory breakdown")
    ap.add_argument("--fps", type=float, default=29.97)
    ap.add_argument("--team-a-label", default="Team A")
    ap.add_argument("--team-b-label", default="Team B")
    ap.add_argument("--pitch-length", type=float, default=PITCH_LENGTH_YD)
    ap.add_argument("--pitch-width", type=float, default=PITCH_WIDTH_YD)
    ap.add_argument("--goal-center-y", type=float, default=None,
                    help="y-coordinate of goal center in pitch yards (defaults to pitch_width/2)")
    ap.add_argument("--min-conf", type=float, default=0.30)
    ap.add_argument("--possession-radius-yd", type=float, default=3.5)
    ap.add_argument("--possession-hold-s", type=float, default=0.30)
    ap.add_argument("--circle-cooldown-s", type=float, default=1.5)
    ap.add_argument("--max-player-speed-yd-s", type=float, default=12.0)
    safe_output.add_cli_args(ap)
    a = ap.parse_args()
    safe_output.configure_cli(a, [getattr(a, 'out', None), getattr(a, 'out_heatmaps_png', None), getattr(a, 'out_territory_png', None)])

    tracks_data = json.load(open(a.tracks))
    homography = load_homography(a.homography)
    ball_data = json.load(open(a.ball))
    player_profiles = json.load(open(a.player_profiles)) if a.player_profiles else None

    want_spatial = bool(a.out_heatmaps_png or a.out_territory_png)
    res = compute_match_stats(
        tracks_data=tracks_data,
        homography=homography,
        ball_data=ball_data,
        player_profiles=player_profiles,
        fps=a.fps,
        team_a_label=a.team_a_label,
        team_b_label=a.team_b_label,
        pitch_length=a.pitch_length,
        pitch_width=a.pitch_width,
        goal_center_y=a.goal_center_y,
        min_conf=a.min_conf,
        possession_radius_yd=a.possession_radius_yd,
        possession_hold_s=a.possession_hold_s,
        circle_cooldown_s=a.circle_cooldown_s,
        max_player_speed_yd_s=a.max_player_speed_yd_s,
        collect_spatial=want_spatial,
    )
    if want_spatial:
        stats, spatial = res
    else:
        stats, spatial = res, None

    with safe_output.cli_open(a.out, "w") as fh:
        json.dump(stats, fh, indent=2)

    if a.out_heatmaps_png and spatial is not None:
        render_heatmaps_png(stats, spatial, a.out_heatmaps_png)
    if a.out_territory_png and spatial is not None:
        render_territory_png(stats, spatial, a.out_territory_png)

    compact = {
        "total_frames": stats["video"]["total_frames"],
        "ball_coverage": stats["ball_coverage"],
        "defending_side": stats["defending_side"],
        "territory": stats["territory"],
        "circle_entries": stats["circle_entries"],
        "possession": stats["possession"],
        "n_named_players": len(stats["named_players"]),
        "runtime": stats["runtime"],
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
