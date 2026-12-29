"""QA v6: missing, empty, left-out and wrong-game inputs fail; per-game cases; GK circle checks."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import qa_v6_checks as q6  # noqa: E402
import pre_delivery_qa_gate_v6 as g6  # noqa: E402

N = 6


def _tracks(gk_boxes=None, umpires=True):
    frames = []
    for fi in range(N):
        ts = [dict(track_id=1, conf=0.9, bbox=[100, 100, 140, 200], team="A")]
        if umpires:
            ts.append(dict(track_id=2, conf=0.9, bbox=[300, 100, 340, 200], team="umpire"))
        for b in (gk_boxes or {}).get(fi, []):
            ts.append(b)
        frames.append(dict(win_frame=fi, tracks=ts))
    return dict(frames=frames, cleaning={"v5": {"links": [dict(speed_mps=2.0)], "relinks": 1}})


def _ball():
    return dict(frames=[dict(frame=fi, ball=[200.0, 300.0], conf=0.9) for fi in range(N)])


def _H():
    # image (u, v) -> pitch: x = u / 10, y = v / 10
    H = np.array([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 1.0]])
    return np.stack([H] * N), np.ones(N, bool)


@pytest.fixture
def game(tmp_path):
    H, v = _H()
    hp = tmp_path / "pitch_H.npz"
    np.savez(hp, H_img_to_pitch_yd=H, valid_mask=v)
    md5 = hashlib.md5(hp.read_bytes()).hexdigest()
    cfg = dict(games={"g": dict(name="g", homography_md5=[md5], n_frames=N, cases={}, regression=None)})
    cp = tmp_path / "games.json"
    cp.write_text(json.dumps(cfg))
    tp = tmp_path / "tracks.json"
    tp.write_text(json.dumps(_tracks()))
    bp = tmp_path / "ball.json"
    bp.write_text(json.dumps(_ball()))
    return dict(dir=tmp_path, cfg=str(cp), tracks=str(tp), ball=str(bp), H=str(hp))


def run(game, **kw):
    args = dict(game_id="g", tracks_path=game["tracks"], ball_path=game["ball"], homography_path=game["H"],
                games_config=game["cfg"], analysis_root=str(game["dir"]))
    args.update(kw)
    return g6.run_gate_v6(**args)


def test_unknown_game_fails_every_check(game):
    rep = run(game, game_id="other")
    assert rep["checks"]["game_identity"]["status"] == "FAIL"
    assert all(c["status"] == "FAIL" for c in rep["checks"].values())


def test_wrong_game_homography_fails(game, tmp_path):
    H, v = _H()
    other = tmp_path / "other_H.npz"
    np.savez(other, H_img_to_pitch_yd=H * 1.0 + 0, valid_mask=v, extra=np.zeros(1))
    rep = run(game, homography_path=str(other))
    assert rep["checks"]["game_identity"]["status"] == "FAIL"
    assert rep["checks"]["gk_outside_circle"]["status"] == "FAIL"


def test_wrong_game_frame_count_fails(game, tmp_path):
    t = _tracks()
    t["frames"].append(dict(win_frame=N, tracks=[]))
    p = tmp_path / "long_tracks.json"
    p.write_text(json.dumps(t))
    rep = run(game, tracks_path=str(p))
    assert rep["checks"]["game_identity"]["status"] == "FAIL"


def test_missing_homography_fails(game, tmp_path):
    rep = run(game, homography_path=str(tmp_path / "nope.npz"))
    assert rep["overall"] == "FAIL"
    assert rep["checks"]["keeper_missing_near_goal"]["status"] == "FAIL"


def test_empty_tracks_fail(game, tmp_path):
    p = tmp_path / "empty.json"
    p.write_text(json.dumps(dict(frames=[])))
    rep = run(game, tracks_path=str(p))
    assert rep["checks"]["game_identity"]["status"] == "FAIL"


def test_missing_video_and_source_fail_render_sanity(game):
    rep = run(game)
    assert rep["checks"]["render_sanity"]["status"] == "FAIL"
    assert "video" in rep["checks"]["render_sanity"]["reason"]


def test_missing_source_fails_render_sanity(game, tmp_path):
    vid = tmp_path / "v.mp4"
    vid.write_bytes(b"x")
    rep = run(game, video=str(vid))
    assert rep["checks"]["render_sanity"]["status"] == "FAIL"
    assert "source" in rep["checks"]["render_sanity"]["reason"]


def test_rendered_names_left_out_fails(game):
    rep = run(game)
    assert rep["checks"]["rendered_names_visible"]["status"] == "FAIL"


def test_missing_profiles_fail_roster_checks(game):
    rep = run(game)
    for k in ("roster_team_mismatch", "roster_jersey_mismatch", "roster_name_duplicate", "team_a_name_once_per_frame"):
        assert rep["checks"][k]["status"] == "FAIL", k


def test_missing_reads_fail(game):
    rep = run(game)
    assert rep["checks"]["propagated_name_conflict"]["status"] == "FAIL"


def test_empty_reads_fail(game, tmp_path):
    p = tmp_path / "reads.json"
    p.write_text("{}")
    rep = run(game, reads_path=str(p))
    assert rep["checks"]["propagated_name_conflict"]["status"] == "FAIL"
    assert "empty" in rep["checks"]["propagated_name_conflict"]["reason"]


def test_missing_renderer_fails_radar(game):
    rep = run(game)
    assert rep["checks"]["radar_orientation"]["status"] == "FAIL"


def test_relink_speed_reads_propagation_file(game, tmp_path):
    t = _tracks()
    t["cleaning"]["v5"] = {"relinks": 2}
    p = tmp_path / "tracks_nolinks.json"
    p.write_text(json.dumps(t))
    rep = run(game, tracks_path=str(p))
    assert rep["checks"]["relink_speed"]["status"] == "FAIL"
    prop = tmp_path / "propagation_v5.json"
    prop.write_text(json.dumps(dict(links=[dict(speed_mps=3.0), dict(speed_mps=12.0)])))
    rep = run(game, tracks_path=str(p), propagation_path=str(prop))
    assert rep["checks"]["relink_speed"]["status"] == "FAIL"
    assert rep["checks"]["relink_speed"]["impossible_speed_relinks"] == 1
    prop.write_text(json.dumps(dict(links=[dict(speed_mps=3.0)])))
    rep = run(game, tracks_path=str(p), propagation_path=str(prop))
    assert rep["checks"]["relink_speed"]["status"] == "PASS"


def test_zero_umpires_whole_game_fails(game, tmp_path):
    p = tmp_path / "noump.json"
    p.write_text(json.dumps(_tracks(umpires=False)))
    rep = run(game, tracks_path=str(p))
    assert rep["checks"]["max_umpires_per_frame"]["status"] == "FAIL"
    rep = run(game)
    assert rep["checks"]["max_umpires_per_frame"]["status"] == "PASS"


def test_per_game_cases_not_applicable(game):
    rep = run(game)
    for k in ("gk_label_invalid", "real_player_hidden", "stationary_ball_0636"):
        assert rep["checks"][k]["status"] == "NOT_APPLICABLE", k


def test_regression_missing_drawn_fails(game, tmp_path):
    cfg = json.load(open(game["cfg"]))
    cfg["games"]["g"]["regression"] = dict(kind="game_b_cases", cases="none.json", base_drawn="b.pkl", base_tracks="b.json")
    Path(game["cfg"]).write_text(json.dumps(cfg))
    rep = run(game)
    assert rep["checks"]["drawn_regression_cases"]["status"] == "FAIL"


def test_gk_outside_circle_inside_25_is_warning_only():
    H, v = _H()
    # pitch (17.8, 16.1): outside the left circle but inside the left 25 yd area -> warning, not fail
    far = dict(track_id=301, conf=0.9, bbox=[160, 60, 196, 161], team="gk")
    near = dict(track_id=295, conf=0.9, bbox=[20, 200, 48, 294], team="gk")  # pitch (3.4, 29.4)
    r = q6.check_gk_outside_circle(_tracks({fi: [far] for fi in range(N)}), H, v)
    assert r["status"] == "PASS" and r["outside_circle_inside_25_boxes"] == N and r["beyond_own_25_boxes"] == 0
    assert r["warning"]
    assert q6.check_gk_outside_circle(_tracks({fi: [near] for fi in range(N)}), H, v)["status"] == "PASS"


def test_gk_beyond_own_25_fails():
    H, v = _H()
    # right-end keeper (most boxes near x 97) seen at pitch x 60: beyond its own 25 (x < 74)
    at_goal = dict(track_id=144, conf=0.9, bbox=[970, 200, 990, 267], team="gk")
    mid = dict(track_id=144, conf=0.9, bbox=[600, 200, 620, 267], team="gk")
    boxes = {fi: [at_goal] for fi in range(N)}
    boxes[0] = [mid]
    r = q6.check_gk_outside_circle(_tracks(boxes), H, v)
    assert r["status"] == "FAIL" and r["beyond_own_25_boxes"] == 1
    assert r["own_end_by_track"]["144"] == "right"
    # just inside the 25 line plus tolerance (x 74.5) is a warning, not a fail
    edge = dict(track_id=144, conf=0.9, bbox=[745, 200, 765, 267], team="gk")
    boxes[0] = [edge]
    r = q6.check_gk_outside_circle(_tracks(boxes), H, v)
    assert r["status"] == "PASS" and r["outside_circle_inside_25_boxes"] == 1


def test_gk_outside_circle_missing_homography_share_fails():
    H, v = _H()
    v = v.copy()
    v[:] = False
    near = dict(track_id=295, conf=0.9, bbox=[20, 200, 48, 294], team="gk")
    r = q6.check_gk_outside_circle(_tracks({fi: [near] for fi in range(N)}), H, v)
    assert r["status"] == "FAIL" and "homography missing" in r["reason"]
    assert q6.check_gk_outside_circle(_tracks(), None, None)["status"] == "FAIL"


def test_circle_uses_goal_centre_26_667():
    # a keeper at y 26.7 on the goal line is inside; y 30 is still inside the mouth area
    assert q6.circle_distance(1.0, 26.667, 0) == 0
    assert q6.circle_distance(17.8, 16.1, 0) > 1.0
    assert q6.circle_distance(3.4, 29.4, 0) == 0


def test_compare_cases_worse_and_accepted():
    base = [dict(id="a", status="pass"), dict(id="b", status="partial")]
    now = [dict(id="a", status="partial"), dict(id="b", status="fail")]
    worse, acc = q6.compare_cases(now, base, {"b"})
    assert [w["id"] for w in worse] == ["a"]
    assert [w["id"] for w in acc] == ["b"]


def test_wrong_name_case_passes_when_box_is_bare():
    tracks = _tracks()
    for fr in tracks["frames"]:
        fr["tracks"].append(dict(track_id=1187, conf=0.9, bbox=[200, 100, 240, 200], team="A"))
    drawn = {}  # nothing drawn on 1187: bare, so it is not named 21
    gt = dict(identity=[dict(id="owner_f2068_adjacent_not_21", track_id=1187, frames=[2],
                             case_type="wrong_name_regression", truth_number=None,
                             truth_not_number="21", drawn_label_noted="bare (#1187 A)",
                             source="owner_correction")])
    rows = {r["id"]: r for r in q6.score_game_a_cases(gt, drawn, tracks)}
    assert rows["owner_f2068_adjacent_not_21"]["status"] == "pass"
    drawn_bad = {(2, 1187): "21"}
    rows = {r["id"]: r for r in q6.score_game_a_cases(gt, drawn_bad, tracks)}
    assert rows["owner_f2068_adjacent_not_21"]["status"] == "fail"
