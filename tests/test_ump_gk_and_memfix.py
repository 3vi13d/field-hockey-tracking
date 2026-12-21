import json, os, subprocess, sys, tempfile, unittest
import numpy as np

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, SRC)

from adaptive_kit_v3 import (
    classify_non_team_role,
    is_dark_gk_color,
    is_white_jersey_with_dark_overlay,
)
from stitch_tracks import extract_crop
from render_overlay import TEAMCOL, format_badge_text


class TestExtractCropMemory(unittest.TestCase):
    def test_crop_does_not_share_memory_with_frame(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[100:220, 300:360] = (10, 20, 30)
        crop = extract_crop(frame, [300.2, 100.4, 359.8, 219.6])
        self.assertFalse(np.shares_memory(crop, frame))
        self.assertEqual(crop.shape, (120, 60, 3))
        self.assertTrue(np.all(crop == (10, 20, 30)))

    def test_crop_clamps_out_of_bounds_box(self):
        frame = np.ones((100, 100, 3), dtype=np.uint8)
        crop = extract_crop(frame, [-10, -5, 120, 110])
        self.assertFalse(np.shares_memory(crop, frame))
        self.assertEqual(crop.shape, (100, 100, 3))


class TestClassifyNonTeamRole(unittest.TestCase):
    def test_homography_near_left_goal_is_gk(self):
        pts = [(6.0, 28.0), (7.5, 30.0), (8.0, 31.0), (7.0, 29.5)]
        self.assertEqual(classify_non_team_role("goalkeeper", pitch_xy=pts), "gk")
        self.assertEqual(classify_non_team_role(None, pitch_xy=pts), "gk")

    def test_homography_near_right_goal_is_gk(self):
        pts = [(93.0, 30.0), (94.5, 29.0), (92.0, 31.5), (95.0, 30.5)]
        self.assertEqual(classify_non_team_role("goalkeeper", pitch_xy=pts), "gk")

    def test_homography_midfield_never_gk(self):
        pts = [(48.0, 25.0), (50.0, 28.0), (52.0, 30.0), (51.0, 27.0)]
        self.assertEqual(classify_non_team_role("goalkeeper", pitch_xy=pts), "umpire")
        self.assertEqual(classify_non_team_role("pink", pitch_xy=pts), "umpire")
        self.assertEqual(classify_non_team_role(None, pitch_xy=pts), "umpire")

    def test_homography_bright_official_near_goal_stays_umpire(self):
        pts = [(88.0, 20.0), (89.0, 22.0), (87.5, 21.0), (90.0, 19.0)]
        self.assertEqual(classify_non_team_role("pink", pitch_xy=pts), "umpire")
        self.assertEqual(classify_non_team_role("yellow", pitch_xy=pts), "umpire")

    def test_drifted_homography_falls_back_to_colour_cues(self):
        drifted = [(14.0, -7200.0), (14.2, -7300.0), (13.8, -7150.0), (14.1, -7250.0)]
        self.assertEqual(classify_non_team_role("pink", pitch_xy=drifted), "umpire")
        self.assertEqual(classify_non_team_role("goalkeeper", pitch_xy=drifted), "gk")
        self.assertEqual(classify_non_team_role(None, pitch_xy=drifted), "other")

    def test_without_homography_heuristics(self):
        self.assertEqual(classify_non_team_role("pink"), "umpire")
        self.assertEqual(classify_non_team_role("yellow"), "umpire")
        self.assertEqual(classify_non_team_role("goalkeeper"), "gk")
        self.assertEqual(classify_non_team_role("dark_gk"), "gk")
        self.assertEqual(classify_non_team_role(None), "other")


class TestKitEdgeCases(unittest.TestCase):
    def setUp(self):
        self.cent_dark = np.array([131.7, 10.9, -7.9])
        self.cent_light = np.array([206.1, 4.1, 4.2])

    def test_dark_gk_with_moderate_sat_and_low_chroma(self):
        up3 = np.array([130.0, -1.0, -2.0])
        self.assertTrue(is_dark_gk_color(up3, 27.0, self.cent_dark, self.cent_light, True))

    def test_white_jersey_with_dark_number_rescued(self):
        self.assertTrue(
            is_white_jersey_with_dark_overlay(0.21, 32.0, self.cent_dark, self.cent_light)
        )

    def test_blue_jersey_not_rescued_as_white(self):
        self.assertFalse(
            is_white_jersey_with_dark_overlay(0.04, 51.0, self.cent_dark, self.cent_light)
        )
        self.assertFalse(
            is_white_jersey_with_dark_overlay(0.25, 60.0, self.cent_dark, self.cent_light)
        )


class TestStitchRoleSeparation(unittest.TestCase):
    def test_umpire_never_merges_with_gk_or_outfield(self):
        with tempfile.TemporaryDirectory() as d:
            # Frames 0..9: umpire (id 1); Frames 13..22: gk (id 2) at exact same position;
            # Frames 26..35: Team A (id 3) at exact same position;
            # Frames 39..48: Team B (id 4) at exact same position;
            # Frames 52..61: umpire (id 5) at same position (too far from id 1 if max_gap=10).
            # Also a second umpire (id 6) at frames 13..22 shifted right, and same-role continuation
            # (id 7) at frames 26..35 shifted right so umpire->umpire DOES stitch.
            frames = []
            teams = []
            for i in range(65):
                tr = []
                tm = []
                if 0 <= i <= 9:
                    tr.append(dict(track_id=1, conf=0.9, bbox=[200, 200, 250, 340]))
                    tm.append("umpire")
                if 13 <= i <= 22:
                    tr.append(dict(track_id=2, conf=0.9, bbox=[202, 200, 252, 340]))
                    tm.append("gk")
                    tr.append(dict(track_id=6, conf=0.9, bbox=[500, 200, 550, 340]))
                    tm.append("umpire")
                if 26 <= i <= 35:
                    tr.append(dict(track_id=3, conf=0.9, bbox=[204, 200, 254, 340]))
                    tm.append("A")
                    tr.append(dict(track_id=7, conf=0.9, bbox=[502, 200, 552, 340]))
                    tm.append("umpire")
                if 39 <= i <= 48:
                    tr.append(dict(track_id=4, conf=0.9, bbox=[206, 200, 256, 340]))
                    tm.append("B")
                if 52 <= i <= 61:
                    tr.append(dict(track_id=5, conf=0.9, bbox=[208, 200, 258, 340]))
                    tm.append("other")
                frames.append(dict(win_frame=i, tracks=tr))
                teams.append(tm)
            inp_p = os.path.join(d, "inp.json")
            tm_p = os.path.join(d, "teams.json")
            out_p = os.path.join(d, "out.json")
            with open(inp_p, "w") as f:
                json.dump(dict(frames=frames), f)
            with open(tm_p, "w") as f:
                json.dump(dict(teams=teams), f)
            subprocess.run(
                [
                    sys.executable, os.path.join(SRC, "stitch_tracks.py"),
                    "--inp", inp_p, "--team_json", tm_p, "--out", out_p,
                    "--max_gap", "10", "--drop_low_turf", "0", "--drop_low_turf_conf", "0",
                    "--drop_empty_grass", "0",
                ],
                check=True, capture_output=True,
            )
            with open(out_p) as f:
                out = json.load(f)
            by_team = {}
            for fr in out["frames"]:
                for t in fr["tracks"]:
                    by_team.setdefault(t["team"], set()).add(t["track_id"])
            # All 5 roles must stay distinct (no cross-role track IDs).
            all_ids = [tid for s in by_team.values() for tid in s]
            self.assertEqual(len(all_ids), len(set(all_ids)))
            self.assertEqual(set(by_team.keys()), {"umpire", "gk", "A", "B", "other"})
            # Same-role umpire id 6 + id 7 should merge into one track (total 2 umpire tracks: id 1 and merged 6+7).
            self.assertEqual(len(by_team["umpire"]), 2)


class TestRenderOverlayBadges(unittest.TestCase):
    def test_badge_formatting(self):
        self.assertEqual(format_badge_text("umpire", 33), "UMP #33")
        self.assertEqual(format_badge_text("gk", 126), "GK #126")
        self.assertEqual(format_badge_text("A", 2), "#2")
        self.assertEqual(format_badge_text("B", 4), "#4")
        self.assertEqual(format_badge_text("other", 9), "#9")

    def test_distinct_colours_for_all_roles(self):
        roles = ["A", "B", "umpire", "gk", "other"]
        for r in roles:
            self.assertIn(r, TEAMCOL)
        self.assertEqual(len({TEAMCOL[r] for r in roles}), len(roles))


if __name__ == "__main__":
    unittest.main()
