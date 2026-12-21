import os
import sys
import tempfile
import unittest
import cv2
import numpy as np

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from ball_homography import HomographySequence
from match_stats import (
    classify_territory_zone,
    compute_match_stats,
    compute_named_player_stats,
    compute_possession_and_events,
    count_circle_entries,
    infer_defending_sides,
    is_in_shooting_circle,
    render_heatmaps_png,
    render_territory_png,
)
from render_overlay import draw_stats_hud, get_frame_stats


def _make_scale_homography(n_frames, sx=10.0, sy=10.0):
    """Simple image-to-pitch homography: px = u / sx, py = v / sy."""
    H = np.zeros((n_frames, 3, 3), dtype=np.float64)
    H[:, 0, 0] = 1.0 / sx
    H[:, 1, 1] = 1.0 / sy
    H[:, 2, 2] = 1.0
    return HomographySequence(H, np.ones(n_frames, dtype=bool))


def _bbox_at_pitch(px, py, sx=10.0, sy=10.0):
    """Create a synthetic bbox whose foot point projects to (px, py)."""
    cx = px * sx
    cy = py * sy
    return [cx - 15.0, cy - 60.0, cx + 15.0, cy]


class TestMatchStatsUnit(unittest.TestCase):
    def test_territory_zone_classification(self):
        self.assertEqual(classify_territory_zone(0.0), "left_25")
        self.assertEqual(classify_territory_zone(24.9), "left_25")
        self.assertEqual(classify_territory_zone(25.0), "midfield")
        self.assertEqual(classify_territory_zone(50.0), "midfield")
        self.assertEqual(classify_territory_zone(75.0), "midfield")
        self.assertEqual(classify_territory_zone(75.1), "right_25")
        self.assertEqual(classify_territory_zone(99.5), "right_25")

    def test_shooting_circle_geometry(self):
        # Center of goal at y=30, posts at y=28 and y=32, radius 16
        self.assertTrue(is_in_shooting_circle(10.0, 30.0, "left", goal_center_y=30.0))
        self.assertTrue(is_in_shooting_circle(15.9, 31.5, "left", goal_center_y=30.0))
        self.assertFalse(is_in_shooting_circle(16.5, 30.0, "left", goal_center_y=30.0))
        self.assertFalse(is_in_shooting_circle(12.0, 50.0, "left", goal_center_y=30.0))
        self.assertTrue(is_in_shooting_circle(90.0, 30.0, "right", goal_center_y=30.0))
        self.assertFalse(is_in_shooting_circle(80.0, 30.0, "right", goal_center_y=30.0))

    def test_gk_defending_side_inference(self):
        # Team A GK near right goal (x=97), Team B GK near left goal (x=3)
        gk_samples = [
            {"frame": i, "x": 97.0, "y": 30.0, "team": "A"} for i in range(10)
        ] + [
            {"frame": i, "x": 3.0, "y": 30.0, "team": "B"} for i in range(10)
        ]
        res = infer_defending_sides(gk_samples, [])
        self.assertEqual(res["A"], "right")
        self.assertEqual(res["B"], "left")
        self.assertEqual(res["method"], "gk_team_positions")

        # Outfield fallback when GK has no team label
        outfield = [([20.0, 30.0], [70.0, 80.0]) for _ in range(20)]
        res2 = infer_defending_sides([], outfield)
        self.assertEqual(res2["A"], "left")
        self.assertEqual(res2["B"], "right")

        # Default fallback when empty
        res3 = infer_defending_sides([], [])
        self.assertEqual(res3["A"], "left")
        self.assertEqual(res3["B"], "right")
        self.assertEqual(res3["method"], "default_fallback")

    def test_circle_entry_hysteresis(self):
        # Enters at f=10..15, briefly exits for 5 frames (< cooldown=15), re-enters f=21..25 (same entry!),
        # then exits for 20 frames (>= cooldown=15), re-enters at f=46..50 (new entry!).
        in_frames = list(range(10, 16)) + list(range(21, 26)) + list(range(46, 51))
        count, entry_frames = count_circle_entries(in_frames, total_frames=60, cooldown_frames=15)
        self.assertEqual(count, 2)
        self.assertEqual(entry_frames, [10, 46])

    def test_possession_smoothing_passes_and_turnovers(self):
        # min_hold=3 frames:
        # Team A player 1 holds 5 frames -> confirmed A
        # Single-frame noise from Team B -> suppressed
        # Team A player 2 holds 4 frames -> 1 pass for Team A
        # Team A track 99 mapped to same player as track 2 holds 4 frames -> NOT a new pass
        # Team B player 10 holds 4 frames -> 1 turnover A->B
        raw = []
        f = 0
        for _ in range(5):
            raw.append((f, "A", 1)); f += 1
        raw.append((f, "B", 10)); f += 1  # single-frame noise
        for _ in range(4):
            raw.append((f, "A", 2)); f += 1
        for _ in range(4):
            raw.append((f, "A", 99)); f += 1  # same player as track 2
        for _ in range(4):
            raw.append((f, "B", 10)); f += 1

        id_map = {"2": "A#7:Player 2", "99": "A#7:Player 2"}
        res = compute_possession_and_events(raw, min_hold_frames=3, track_identity_map=id_map)
        self.assertEqual(res["passes"]["A"], 1)
        self.assertEqual(res["passes"]["B"], 0)
        self.assertEqual(res["turnovers"]["A_to_B"], 1)
        self.assertEqual(res["turnovers"]["B_to_A"], 0)
        self.assertGreater(res["team_a_pct"], 70.0)
        self.assertAlmostEqual(res["team_a_pct"] + res["team_b_pct"], 100.0, places=1)

    def test_named_player_distance_outlier_rejection(self):
        # Player moves steadily at 3 yd/s for 30 frames (1s -> 3 yd), then suffers a 40-yd homography jump in 1 frame
        fps = 30.0
        samples = [(i, 50.0 + i * 0.1, 30.0) for i in range(31)]  # 0.1 yd/frame = 3 yd/s, total 3.0 yd
        samples.append((31, 93.0, 30.0))  # 40-yd jump in 1 frame (1200 yd/s) -> must be filtered
        samples.append((32, 93.1, 30.0))  # 0.1 yd/frame = 3 yd/s -> valid (+0.1 yd)
        obs = {
            "A#10:Player 1": {
                "jersey_number": "10",
                "player_name": "Player 1",
                "team": "A",
                "track_ids": {1},
                "frames_seen": set(range(33)),
                "pitch_samples": samples,
                "touch_frames": [5, 6, 7, 50],  # 5..7 = 1 touch, 50 = 2nd touch after 1s cooldown
            }
        }
        res = compute_named_player_stats(obs, defending_side={"A": "left", "B": "right"}, fps=fps, max_speed_yd_s=12.0)
        self.assertEqual(len(res), 1)
        p = res[0]
        self.assertEqual(p["player_name"], "Player 1")
        self.assertEqual(p["outlier_steps_filtered"], 1)
        self.assertAlmostEqual(p["distance_yd"], 3.1, places=1)
        self.assertAlmostEqual(p["avg_speed_yd_s"], 3.0, places=1)
        self.assertEqual(p["ball_touches"], 2)
        self.assertGreater(p["attacking_half_pct"], 95.0)

    def test_end_to_end_stats_pngs_and_hud_overlay(self):
        n_frames = 90
        fps = 30.0
        homog = _make_scale_homography(n_frames, sx=10.0, sy=10.0)

        tracks_frames = []
        ball_frames = []
        for f in range(n_frames):
            # Team A attacks right; Player 1 dribbles from x=60 to x=92 (entering right circle around f=72)
            px_a = 60.0 + 0.36 * f
            py_a = 30.0
            px_b = 85.0
            py_b = 35.0
            tracks_frames.append({
                "win_frame": f,
                "tracks": [
                    {"track_id": 1, "conf": 0.9, "bbox": _bbox_at_pitch(px_a, py_a), "team": "A"},
                    {"track_id": 2, "conf": 0.9, "bbox": _bbox_at_pitch(px_b, py_b), "team": "B"},
                    {"track_id": 3, "conf": 0.9, "bbox": _bbox_at_pitch(4.0, 30.0), "team": "gk", "gk_team": "A"},
                ],
            })
            if f < 80:
                ball_frames.append({
                    "frame": f,
                    "ball": [px_a * 10.0 + 5.0, py_a * 10.0],
                    "conf": 0.6,
                    "interpolated": (f % 10 == 0),
                })
            else:
                ball_frames.append({"frame": f, "ball": None})

        profiles = {
            "tracks": {
                "1": {"jersey_number": "9", "player_name": "Player 1", "team": "A"},
            }
        }
        stats, spatial = compute_match_stats(
            {"frames": tracks_frames},
            homog,
            {"frames": ball_frames},
            player_profiles=profiles,
            fps=fps,
            team_a_label="Team A",
            team_b_label="Team B",
            collect_spatial=True,
        )

        self.assertEqual(stats["defending_side"]["A"], "left")
        self.assertEqual(stats["ball_coverage"]["tracked_ball_frames"], 80)
        self.assertEqual(stats["ball_coverage"]["missing_ball_frames"], 10)
        self.assertEqual(stats["ball_coverage"]["interpolated_ball_frames"], 8)
        self.assertEqual(stats["ball_coverage"]["real_ball_frames"], 72)
        self.assertGreaterEqual(stats["circle_entries"]["ball"]["team_a_attacking"], 1)
        self.assertGreater(stats["possession"]["team_a_pct"], 90.0)
        self.assertEqual(len(stats["named_players"]), 1)
        self.assertEqual(stats["named_players"][0]["player_name"], "Player 1")

        # Test PNG generation and HUD overlay rendering
        with tempfile.TemporaryDirectory() as td:
            hm_path = os.path.join(td, "heatmaps.png")
            tr_path = os.path.join(td, "territory.png")
            render_heatmaps_png(stats, spatial, hm_path)
            render_territory_png(stats, spatial, tr_path)
            self.assertTrue(os.path.exists(hm_path) and os.path.getsize(hm_path) > 5000)
            self.assertTrue(os.path.exists(tr_path) and os.path.getsize(tr_path) > 5000)

        frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
        fstats = get_frame_stats(stats, 75)
        self.assertIsNotNone(fstats)
        out = draw_stats_hud(frame.copy(), fstats, "Team A", "Team B")
        # HUD modifies top-right pixels while leaving bottom-left untouched
        self.assertGreater(int(np.abs(out[:200, -400:].astype(int) - frame[:200, -400:].astype(int)).sum()), 10000)
        self.assertEqual(int(np.abs(out[-200:, :400].astype(int) - frame[-200:, :400].astype(int)).sum()), 0)


if __name__ == "__main__":
    unittest.main()
