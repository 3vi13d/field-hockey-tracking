#!/usr/bin/env python3
"""Pre-delivery QA gate v6: hardened inputs, goalkeeper circle checks, per-game cases, regression cases.

New version beside the v5 gate; the v5 files are not changed. Differences from v5:
  * --game is required. The homography MD5, and the tracks and ball frame counts, must match that
    game (configs/qa_v6_games.json), otherwise every check fails as the wrong game.
  * Every check FAILS when a required input is missing, empty or left out. No check is skipped.
  * New check gk_outside_circle.
  * keeper_missing_near_goal fails, and needs the GK box inside that goal's circle.
  * game A only cases (track 401, the 04:36 bench ids, the 06:36 ball window) come from per-game lists.
    A game without a list gets NOT_APPLICABLE.
  * relink_speed reads cleaning.v5.links, or v5/work/propagation_v5.json when that key is missing.
  * max_umpires_per_frame fails when no umpire is drawn in the whole game.
  * drawn_regression_cases scores the final drawn output (drawn pickle) on the game's regression
    cases. A case worse than the promoted base fails unless it is an accepted trade-off in the
    promotion record.

Usage (from an analysis root):
  python pre_delivery_qa_gate_v6.py --game game_b --tracks T.json --ball B.json --homography pitch_H.npz \
      --video RENDER.mp4 --source SOURCE.mp4 --player-profiles player_profiles.json --reads READS.json \
      --renderer render_overlay.py --drawn DRAWN.pkl --out RUN_DIR/qa_gate_v6.json --run-dir RUN_DIR
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for _p in (Path.cwd(), *HERE.parents):
    if (_p / "safe_output.py").is_file() and str(_p) not in sys.path:
        sys.path.append(str(_p))
import qa_v6_checks as q6  # noqa: E402

NOT_FAIL = ("PASS", "NOT_APPLICABLE")


def _load_module(name, candidates):
    for c in candidates:
        if c.is_file():
            spec = importlib.util.spec_from_file_location(name, c)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(f"{name} not found in {[str(c) for c in candidates]}")


def load_base_modules():
    gate = _load_module("qa_gate_base", [HERE / "pre_delivery_qa_gate.py", HERE / "pre_delivery_qa_gate_v5.py"])
    checks = _load_module("qa_checks_base", [HERE / "qa_checks.py", HERE / "qa_v5_checks.py"])
    return gate, checks


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path):
    if not path or not os.path.isfile(path):
        return None, "missing"
    try:
        with open(path) as f:
            d = json.load(f)
    except Exception as e:  # unreadable counts as missing
        return None, f"unreadable: {e}"
    return d, None


def fail(reason, **kw):
    return dict(status="FAIL", reason=reason, **kw)


def find_propagation(tracks_path, given=None):
    if given:
        return given if os.path.isfile(given) else None
    start = Path(tracks_path).resolve().parent
    for parent in [start, *start.parents]:
        cand = parent / "v5" / "work" / "propagation_v5.json"
        if cand.is_file():
            return str(cand)
    return None


def run_gate_v6(game_id, tracks_path, ball_path, homography_path, video=None, source=None, fps=None,
                teams_path=None, profiles_path=None, renderer_path=None, reads_path=None,
                propagation_path=None, drawn_path=None, base_drawn_path=None, base_tracks_path=None,
                promotion_record=None, games_config=None, analysis_root=None, cases_path=None,
                image_size=(1920, 1080)):
    gate, qc = load_base_modules()
    cfg_path = games_config or str(HERE.parent / "configs" / "qa_v6_games.json")
    local_cfg = HERE.parent / "configs" / "qa_v6_games.local.json"
    if not games_config and local_cfg.is_file():
        cfg_path = str(local_cfg)  # local game ids and paths, not committed
    cfg = json.load(open(cfg_path))
    games = cfg["games"]
    checks = {}
    inputs = dict(game=game_id, tracks=tracks_path, ball=ball_path, homography=homography_path, video=video,
                  source=source, teams=teams_path, player_profiles=profiles_path, renderer=renderer_path,
                  reads=reads_path, propagation=propagation_path, drawn=drawn_path)

    tracks, t_err = _read_json(tracks_path)
    ball, b_err = _read_json(ball_path)
    H_arr = valid = None
    h_err = None
    h_md5 = None
    if not homography_path or not os.path.isfile(homography_path):
        h_err = "missing"
    else:
        try:
            z = np.load(homography_path)
            H_arr, valid = z["H_img_to_pitch_yd"], z["valid_mask"]
            h_md5 = md5(homography_path)
        except Exception as e:
            h_err = f"unreadable: {e}"

    # ---- game identity
    game = games.get(game_id)
    problems = []
    if game is None:
        problems.append(f"unknown game {game_id!r}; known: {sorted(games)}")
    else:
        if h_err:
            problems.append(f"homography {h_err}")
        elif h_md5 not in game["homography_md5"]:
            problems.append(f"homography MD5 {h_md5} is not the {game_id} homography")
        n = game["n_frames"]
        if tracks and len(tracks.get("frames", [])) != n:
            problems.append(f"tracks have {len(tracks.get('frames', []))} frames, {game_id} has {n}")
        if ball and len(ball.get("frames", [])) != n:
            problems.append(f"ball file has {len(ball.get('frames', []))} frames, {game_id} has {n}")
        if H_arr is not None and len(H_arr) != n:
            problems.append(f"homography has {len(H_arr)} frames, {game_id} has {n}")
    if tracks is not None and not tracks.get("frames"):
        t_err = "empty"
    if ball is not None and not ball.get("frames"):
        b_err = "empty"
    if t_err:
        problems.append(f"tracks {t_err}")
    if b_err:
        problems.append(f"ball file {b_err}")
    inputs["homography_md5"] = h_md5
    identity_ok = not problems

    names = ["static_turf_mark_locks", "duplicate_stacked_boxes", "post_roi_jump_guard", "render_sanity",
             "player_team_colour_flips", "player_teleports", "umpire_player_flips", "max_umpires_per_frame",
             "roster_team_mismatch", "gk_label_invalid", "gk_outside_circle", "keeper_missing_near_goal",
             "team_box_outside_pitch", "real_player_hidden", "roster_jersey_mismatch", "roster_name_duplicate",
             "team_a_confirmed_number_share", "identity_switches_per_min", "umpire_identity_count",
             "umpire_labels",
             "radar_orientation", "stationary_ball_0636", "lock_lost_ball", "propagated_name_conflict",
             "same_name_two_tracks", "team_a_name_once_per_frame", "relink_speed", "rendered_names_visible", "rendered_label_glyphs",
             "drawn_regression_cases"]
    checks["game_identity"] = dict(status="PASS" if identity_ok else "FAIL", problems=problems,
                                   rule="FAIL if --game is unknown, or the homography MD5 or frame counts do not match that game")
    if not identity_ok:
        for nm in names:
            checks[nm] = fail("input check failed: " + "; ".join(problems))
        return _finish(inputs, checks)

    if fps is None:
        fps = float(ball.get("fps") or 29.97)
    cases = game.get("cases", {})
    root = analysis_root or os.getcwd()

    # homography coverage for ball checks
    ball_frames = [d for d in ball["frames"] if d.get("ball")]
    ball_no_h = sum(1 for d in ball_frames if d["frame"] >= len(valid) or not valid[d["frame"]])
    ball_h_share = ball_no_h / len(ball_frames) if ball_frames else 1.0

    def ball_h_problem():
        if not ball_frames:
            return "ball file has no ball positions"
        if ball_h_share > q6.MAX_MISSING_H_SHARE:
            return f"homography missing on {ball_no_h} of {len(ball_frames)} ball frames ({ball_h_share:.1%})"
        return None

    # 1-3 ball checks
    p = ball_h_problem()
    if p:
        checks["static_turf_mark_locks"] = fail(p)
        checks["post_roi_jump_guard"] = fail(p)
    else:
        st = gate.check_static(ball, H_arr, valid)
        if st["status"] == "FAIL":
            frames = {d["frame"]: d for d in ball["frames"]}
            kept = []
            runs = gate.find_pan_drift_runs(ball["frames"], H_arr, valid)
            for run in runs:
                restored = 0
                for fi in range(run["start"], run["end"] + 1):
                    d = frames.get(fi)
                    if not d or not d.get("ball"):
                        continue
                    tag = d.get("restored_v3c") or d.get("restored_v4") or d.get("restored")
                    if tag in ("continues_to_kept_same_spot", "continues_from_kept_same_spot", "stationary_gap_fill",
                               "stick_hold_0636", "departs_to_kept_trajectory", "departure_bridge_0636",
                               "stick_hold", "departure_bridge"):
                        restored += 1
                if restored == 0:
                    kept.append(run)
            st = dict(st)
            st["n_pan_drift_runs"] = len(kept)
            st["status"] = "FAIL" if (st["n_strong_spots"] or kept) else "PASS"
        checks["static_turf_mark_locks"] = st
        checks["post_roi_jump_guard"] = gate.check_jumps(ball, H_arr, valid, fps)
    checks["duplicate_stacked_boxes"] = gate.check_duplicates(tracks)

    # 4 render sanity: video and source required
    if not video or not os.path.isfile(video):
        checks["render_sanity"] = fail("rendered video missing or not given")
    elif not source or not os.path.isfile(source):
        checks["render_sanity"] = fail("source video missing or not given")
    else:
        rs = gate.check_render(tracks, ball, video, source)
        probs = list(rs.get("problems", []))
        v = rs.get("video") or {}
        if v.get("error") or not v:
            probs.append("rendered video unreadable")
        s = rs.get("source") or {}
        if not s or s.get("error"):
            probs.append("source video unreadable")
        rs = dict(rs, problems=probs, status="FAIL" if probs else "PASS")
        checks["render_sanity"] = rs

    teams = json.load(open(teams_path)) if teams_path else None
    profiles, p_err = _read_json(profiles_path) if profiles_path else (None, "not given")
    if profiles is not None and not (profiles.get("tracks", profiles) if isinstance(profiles, dict) else profiles):
        profiles, p_err = None, "empty"
    profiles_map = profiles.get("tracks", profiles) if isinstance(profiles, dict) else profiles

    checks["player_team_colour_flips"] = gate.check_team_flips(tracks, teams, profiles)
    checks["player_teleports"] = gate.check_player_teleports(tracks)
    checks["umpire_player_flips"] = gate.check_umpire_player_flips(tracks, teams)

    mu = gate.check_max_umpires(tracks, teams)
    if mu.get("max_umpires_in_a_frame", 0) == 0:
        mu = dict(mu, status="FAIL", reason="no umpire box is drawn in the whole game")
    checks["max_umpires_per_frame"] = mu

    if profiles is None:
        checks["roster_team_mismatch"] = fail(f"player profiles {p_err}")
    else:
        checks["roster_team_mismatch"] = gate.check_roster_team_mismatch(tracks, profiles, teams)

    checks["gk_label_invalid"] = q6.check_gk_label_invalid(tracks, cases.get("gk_label_invalid"), game_id)
    checks["gk_outside_circle"] = q6.check_gk_outside_circle(tracks, H_arr, valid)
    checks["keeper_missing_near_goal"] = q6.check_keeper_missing_near_goal(tracks, H_arr, valid, *image_size)
    checks["team_box_outside_pitch"] = qc.check_team_box_outside_pitch(tracks)
    checks["real_player_hidden"] = q6.check_real_player_hidden(tracks, cases.get("real_player_hidden"), game_id)

    if profiles is None:
        checks["roster_jersey_mismatch"] = fail(f"player profiles {p_err}")
        checks["roster_name_duplicate"] = fail(f"player profiles {p_err}")
    else:
        checks["roster_jersey_mismatch"] = qc.check_roster_jersey_mismatch(tracks, profiles_map)
        checks["roster_name_duplicate"] = qc.check_roster_name_duplicate(tracks, profiles_map)
    share = qc.check_team_a_confirmed_number_share(tracks)
    if not share.get("visible_team_a_boxes"):
        share = dict(share, status="FAIL", reason="no visible Team A boxes")
    checks["team_a_confirmed_number_share"] = share
    checks["identity_switches_per_min"] = qc.check_identity_switches_per_min(tracks, fps)
    checks["umpire_identity_count"] = qc.check_umpire_identity(tracks)
    from umpire_labels import check_umpire_labels
    checks["umpire_labels"] = check_umpire_labels(tracks, teams)

    if not renderer_path or not os.path.isfile(renderer_path):
        checks["radar_orientation"] = fail("renderer source missing or not given")
    else:
        checks["radar_orientation"] = qc.check_radar_orientation(renderer_path)
    checks["stationary_ball_0636"] = q6.check_stationary_ball_window(ball, cases.get("stationary_ball_window"), game_id)

    if len(valid) < len(ball["frames"]):
        checks["lock_lost_ball"] = fail(f"homography valid mask has {len(valid)} frames, ball file has {len(ball['frames'])}")
    else:
        checks["lock_lost_ball"] = qc.check_lock_lost_ball(ball, valid)

    # reads
    reads = None
    reads_problem = None
    cand = reads_path
    if not cand:
        found = gate.find_reads_path(tracks_path, None)
        cand = str(found) if found else None
    if not cand or not os.path.isfile(cand):
        reads_problem = "jersey reads file missing"
    else:
        reads, r_err = _read_json(cand)
        if r_err:
            reads_problem = f"jersey reads file {r_err}"
        elif not reads:
            reads_problem = "jersey reads file empty"
    inputs["reads"] = cand
    roster = None
    if profiles_map:
        roster = {str(v["jersey_number"]) for v in profiles_map.values()
                  if isinstance(v, dict) and v.get("jersey_number") is not None and v.get("player_name")}
    if profiles is not None:
        try:
            roster = set(roster or set()) | set(qc.profile_roster_additions(profiles_path, profiles))
        except (ValueError, OSError, AttributeError) as e:
            roster_problem = str(e)
        else:
            roster_problem = None
    else:
        roster_problem = None
    if reads_problem:
        checks["propagated_name_conflict"] = fail(reads_problem)
    elif roster_problem:
        checks["propagated_name_conflict"] = fail(f"profile roster override: {roster_problem}")
    elif profiles is None:
        checks["propagated_name_conflict"] = fail(f"player profiles {p_err}")
    else:
        pieces = qc.load_conflict_pieces(tracks_path, drawn_path)
        checks["propagated_name_conflict"] = qc.check_propagated_name_conflict(tracks, reads, roster, piece_of=pieces)
    checks["same_name_two_tracks"] = qc.check_same_name_two_tracks(tracks)
    name_once = qc.check_team_a_name_once_per_frame
    if profiles is None:
        checks["team_a_name_once_per_frame"] = fail(f"player profiles {p_err}")
    else:
        checks["team_a_name_once_per_frame"] = name_once(tracks, profiles_map)

    # relink speed
    v5 = tracks.get("cleaning", {}).get("v5")
    links = None
    src = None
    if isinstance(v5, dict) and isinstance(v5.get("links"), list):
        links, src = v5["links"], "tracks cleaning.v5.links"
    else:
        pp = find_propagation(tracks_path, propagation_path)
        inputs["propagation"] = pp
        if pp:
            pd, perr = _read_json(pp)
            if not perr and isinstance(pd, dict) and isinstance(pd.get("links"), list):
                links, src = pd["links"], pp
    if links is None:
        checks["relink_speed"] = fail("re-link list missing (not in tracks cleaning.v5.links or v5/work/propagation_v5.json)")
    elif not links and isinstance(v5, dict) and v5.get("relinks"):
        checks["relink_speed"] = fail(f"re-link list empty but cleaning.v5.relinks is {v5.get('relinks')}")
    else:
        bad = [c for c in links if c.get("speed_mps") is not None and c["speed_mps"] > 9.0]
        nospeed = [c for c in links if c.get("speed_mps") is None]
        checks["relink_speed"] = dict(status="FAIL" if bad else "PASS", relinks=len(links),
                                      impossible_speed_relinks=len(bad), links_without_speed=len(nospeed),
                                      links_source=src, examples=bad[:8],
                                      rule="FAIL if a re-link implies a pitch speed above 9.0 m/s")

    if not video or not os.path.isfile(video):
        checks["rendered_names_visible"] = fail("rendered video missing or not given")
    elif profiles is None:
        checks["rendered_names_visible"] = fail(f"player profiles {p_err}")
    else:
        needs_layout = bool(renderer_path and os.path.isfile(renderer_path) and
                            "def place_labels(" in Path(renderer_path).read_text())
        rn = qc.check_rendered_names_visible(tracks, video, source, profiles_map,
                                             legacy_label_positions=not needs_layout)
        if rn.get("sampled", 0) == 0 and rn.get("status") == "PASS":
            rn = dict(rn, status="FAIL", reason="no confirmed named tracks to sample")
        checks["rendered_names_visible"] = rn

    from label_glyph_qa import check_label_glyphs
    checks["rendered_label_glyphs"] = check_label_glyphs(renderer_path, root, profiles_map, tracks)

    checks["drawn_regression_cases"] = regression_check(game_id, game, root, drawn_path, tracks_path,
                                                        base_drawn_path, base_tracks_path, promotion_record,
                                                        cases_path, tracks)
    return _finish(inputs, checks)


def regression_check(game_id, game, root, drawn_path, tracks_path, base_drawn_path, base_tracks_path,
                     promotion_record, cases_path, tracks):
    reg = game.get("regression")
    rule = ("FAIL if any regression case on the final drawn output is worse than the promoted base, unless the "
            "case is an accepted trade-off in the promotion record; FAIL if the drawn output or base is missing")
    if not reg:
        return q6.not_applicable(game_id, "regression")
    if not drawn_path or not os.path.isfile(drawn_path):
        return fail("drawn output pickle missing or not given", rule=rule)
    base_drawn_path = base_drawn_path or os.path.join(root, reg["base_drawn"])
    base_tracks_path = base_tracks_path or os.path.join(root, reg["base_tracks"])
    for pth, what in ((base_drawn_path, "base drawn output"), (base_tracks_path, "base tracks")):
        if not os.path.isfile(pth):
            return fail(f"{what} missing: {pth}", rule=rule)
    drawn = q6.load_drawn(drawn_path)
    base_drawn = q6.load_drawn(base_drawn_path)
    if not drawn:
        return fail("drawn output pickle empty", rule=rule)
    base_tracks, err = _read_json(base_tracks_path)
    if err:
        return fail(f"base tracks {err}", rule=rule)

    scorer_version = reg.get("scorer_version", 1)
    if scorer_version not in (1, 2):
        return fail(f"unknown regression scorer_version: {scorer_version}", rule=rule)
    drc = importlib.import_module("regression_cases_v2" if scorer_version == 2 else "regression_cases")
    if reg["kind"] == "game_b_cases":
        cp = cases_path or str(HERE.parent / reg["cases"])
        if not os.path.isfile(cp):
            return fail(f"regression cases missing: {cp}", rule=rule)
        cases = drc.load_cases(cp)
        now = [dict(id=r["id"], status=r["status"],
                    **({"to_confirm": True} if r.get("to_confirm") else {}))
               for r in drc.score_cases(cases, drawn, drc.index_tracks(tracks))]
        base = [dict(id=r["id"], status=r["status"]) for r in drc.score_cases(cases, base_drawn, drc.index_tracks(base_tracks))]
    else:
        gp = os.path.join(root, reg["identity_gt"])
        gt, err = _read_json(gp)
        if err:
            return fail(f"identity ground truth {err}: {gp}", rule=rule)
        now = q6.score_game_a_cases(gt, drawn, tracks)
        base = q6.score_game_a_cases(gt, base_drawn, base_tracks)

    extra_path = reg.get("extra_cases")
    if extra_path:
        ep = HERE.parent / extra_path
        extra, err = _read_json(str(ep))
        if err or not isinstance(extra, dict) or not extra.get("cases"):
            return fail(f"extra regression cases {err or 'empty'}: {ep}", rule=rule)
        if extra.get("game_id") != game_id:
            return fail(f"extra regression cases are for another game: {ep}", rule=rule)
        try:
            now += [dict(id=r["id"], status=r["status"],
                         **({"to_confirm": True} if r.get("to_confirm") else {}))
                    for r in drc.score_cases(extra, drawn, drc.index_tracks(tracks))]
            base += [dict(id=r["id"], status=r["status"])
                     for r in drc.score_cases(extra, base_drawn, drc.index_tracks(base_tracks))]
        except (KeyError, TypeError, ValueError) as e:
            return fail(f"extra regression cases invalid: {ep}: {e}", rule=rule)

    accepted = []
    rec_path = promotion_record or (os.path.join(root, game["promotion_record"]) if game.get("promotion_record") else None)
    if rec_path and os.path.isfile(rec_path):
        rec, _ = _read_json(rec_path)
        if isinstance(rec, dict):
            accepted = list(rec.get("accepted_trade_offs") or [])
    pending = {r["id"] for r in now if r.get("to_confirm")}
    worse, acc = q6.compare_cases([r for r in now if r["id"] not in pending], base, set(accepted))
    base_by = {r["id"]: r["status"] for r in base}
    table = [dict(id=r["id"], status=r["status"], base=base_by.get(r["id"]),
                  **({"share": r["share"]} if "share" in r else {}),
                  **({"to_confirm": True} if r["id"] in pending else {})) for r in now]
    enforced = [r for r in now if r["id"] not in pending]
    return dict(status="FAIL" if worse else "PASS", cases=len(enforced),
                passing=sum(r["status"] == "pass" for r in enforced),
                not_passing=[r["id"] for r in enforced if r["status"] != "pass"],
                to_confirm=[dict(id=r["id"], status=r["status"]) for r in now if r["id"] in pending],
                worse_than_base=worse, accepted_worse=acc, accepted_trade_offs=accepted,
                base_version=reg.get("base_version"), per_case=table, rule=rule)


def _finish(inputs, checks):
    overall = "PASS" if all(c["status"] in NOT_FAIL for c in checks.values()) else "FAIL"
    return dict(overall=overall, qa_version="v6", inputs=inputs, checks=checks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--ball", required=True)
    ap.add_argument("--homography", required=True)
    ap.add_argument("--video")
    ap.add_argument("--source")
    ap.add_argument("--fps", type=float)
    ap.add_argument("--teams")
    ap.add_argument("--player-profiles", "--player_profiles", dest="player_profiles")
    ap.add_argument("--renderer")
    ap.add_argument("--reads")
    ap.add_argument("--propagation")
    ap.add_argument("--drawn")
    ap.add_argument("--base-drawn")
    ap.add_argument("--base-tracks")
    ap.add_argument("--promotion-record")
    ap.add_argument("--games-config")
    ap.add_argument("--cases")
    ap.add_argument("--analysis-root", default=os.getcwd())
    ap.add_argument("--out")
    try:
        import safe_output
    except ImportError:
        safe_output = None
    if safe_output is not None and hasattr(safe_output, "add_cli_args"):
        safe_output.add_cli_args(ap)
    a = ap.parse_args()
    if safe_output is not None and a.out:
        if hasattr(safe_output, "configure_cli"):
            safe_output.configure_cli(a, [a.out])
        else:
            safe_output.begin_run(a.analysis_root, "qa_gate_v6", outputs=[a.out], direct=True)
    rep = run_gate_v6(a.game, a.tracks, a.ball, a.homography, a.video, a.source, a.fps, a.teams, a.player_profiles,
                      a.renderer, a.reads, a.propagation, a.drawn, a.base_drawn, a.base_tracks, a.promotion_record,
                      a.games_config, a.analysis_root, a.cases)
    txt = json.dumps(rep, indent=2, default=str)
    if a.out:
        if safe_output is not None and hasattr(safe_output, "cli_open"):
            safe_output.cli_open(a.out, "w").write(txt)
        elif safe_output is not None:
            safe_output.guarded_open(a.out, "w").write(txt)
        else:
            open(a.out, "w").write(txt)
    print(f"OVERALL {rep['overall']}")
    for k, c in rep["checks"].items():
        extra = c.get("reason") or ""
        warn = c.get("warning")
        print(f"  {k} {c['status']}{': ' + str(extra) if extra else ''}{' [warning: ' + str(warn) + ']' if warn else ''}")
    sys.exit(0 if rep["overall"] == "PASS" else 1)


if __name__ == "__main__":
    main()
