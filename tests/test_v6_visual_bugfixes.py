import os, subprocess, sys, unittest
import numpy as np

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, SRC)

from adaptive_kit_v3 import is_dark_gk_color, suppress_other_sandwiches
from stitch_tracks import non_grass_fraction, suppress_duplicate_boxes
from ball_physics_filter import reject_bounce_spikes


class TestDarkGkColor(unittest.TestCase):
    def setUp(self):
        # Chromatic dark outfield kit vs light outfield kit (Lab).
        self.cent_dark = np.array([90.0, 20.0, -25.0])
        self.cent_light = np.array([210.0, 2.0, 4.0])

    def test_black_smock_goalkeeper(self):
        # Very dark achromatic smock, saturation can be moderate.
        up3 = np.array([71.0, 1.0, -2.0])
        self.assertTrue(is_dark_gk_color(up3, 67.0, self.cent_dark, self.cent_light, True))

    def test_charcoal_smock_goalkeeper(self):
        up3 = np.array([132.5, 1.0, 1.0])
        self.assertTrue(is_dark_gk_color(up3, 17.0, self.cent_dark, self.cent_light, True))

    def test_shadowed_white_outfield_not_gk(self):
        # Shadowed white: mid luminance, moderate saturation, not achromatic-dark enough.
        up3 = np.array([91.0, 0.5, -1.0])
        self.assertFalse(is_dark_gk_color(up3, 36.0, self.cent_dark, self.cent_light, True))

    def test_not_far_from_teams_rejected(self):
        up3 = np.array([71.0, 1.0, -2.0])
        self.assertFalse(is_dark_gk_color(up3, 10.0, self.cent_dark, self.cent_light, False))

    def test_achromatic_dark_team_skips_rule(self):
        cent_dark = np.array([40.0, 1.0, 1.0])
        up3 = np.array([71.0, 1.0, -2.0])
        self.assertFalse(is_dark_gk_color(up3, 10.0, cent_dark, self.cent_light, True))


class TestOtherSandwiches(unittest.TestCase):
    def test_short_other_sliver_merged_back(self):
        # Team A, short REF/GK sliver (8 frames), Team A again.
        runs = [[0, 0, 40], [2, 41, 48], [0, 49, 90]]
        out = suppress_other_sandwiches(runs, sandwich_min_run=50)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][0], 0)
        self.assertEqual(out[0][1], 0)
        self.assertEqual(out[0][2], 90)

    def test_long_other_run_kept(self):
        runs = [[0, 0, 40], [2, 41, 100], [0, 101, 140]]
        out = suppress_other_sandwiches(runs, sandwich_min_run=50)
        self.assertEqual([r[0] for r in out], [0, 2, 0])


class TestDuplicateBoxes(unittest.TestCase):
    def test_overlapping_same_team_duplicate_dropped(self):
        real = {"track_id": 3, "bbox": [100, 100, 160, 220], "conf": 0.9, "team": "A"}
        dup = {"track_id": 9, "bbox": [101, 101, 161, 221], "conf": 0.4, "team": "other", "interpolated": True}
        kept, n = suppress_duplicate_boxes([real, dup], {3: 80, 9: 8}, iou_thresh=0.90)
        self.assertEqual(n, 1)
        self.assertEqual([t["track_id"] for t in kept], [3])

    def test_opposite_outfield_teams_kept(self):
        a = {"track_id": 1, "bbox": [100, 100, 160, 220], "conf": 0.9, "team": "A"}
        b = {"track_id": 2, "bbox": [100, 100, 160, 220], "conf": 0.9, "team": "B"}
        kept, n = suppress_duplicate_boxes([a, b], iou_thresh=0.90)
        self.assertEqual(n, 0)
        self.assertEqual(len(kept), 2)


class TestNonGrassFraction(unittest.TestCase):
    def test_green_turf_low_and_player_high(self):
        import cv2
        frame = np.zeros((80, 80, 3), np.uint8)
        frame[:] = (40, 160, 40)  # green turf in BGR
        self.assertLess(non_grass_fraction(frame, [10, 10, 70, 70]), 0.05)
        frame[20:60, 20:60] = (30, 30, 30)  # dark player
        self.assertGreater(non_grass_fraction(frame, [20, 20, 60, 60]), 0.8)

    def test_empty_box(self):
        frame = np.zeros((10, 10, 3), np.uint8)
        self.assertEqual(non_grass_fraction(frame, [5, 5, 5, 5]), 0.0)


class TestMinTrackTurf(unittest.TestCase):
    def test_precluster_min_track_turf_disabled_by_default(self):
        # Dropping low-turf tracks before kit clustering shifted Clip 1 centroids.
        # The option stays available but defaults to off; the drop happens after stitching.
        p = subprocess.run(
            [sys.executable, os.path.join(SRC, "pitch_mask.py"), "--help"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("--min_track_turf", p.stdout)
        self.assertIn("0 disables", p.stdout)
        src = open(os.path.join(SRC, "pitch_mask.py")).read()
        self.assertIn("'--min_track_turf', type=float, default=0.0", src)

    def test_post_stitch_drop_default(self):
        src = open(os.path.join(SRC, "stitch_tracks.py")).read()
        self.assertIn("'--drop_low_turf', type=float, default=0.15", src)


class TestWideBounceSpike(unittest.TestCase):
    def test_wide_window_drops_multiframe_spike(self):
        # Anchors ~30 frames apart and nearly stationary; 3-frame jump ~340 px away.
        track = {
            100: (400.0, 300.0),
            101: (402.0, 301.0),
            106: (740.0, 300.0),
            107: (745.0, 305.0),
            108: (738.0, 298.0),
            131: (404.0, 300.0),
            132: (405.0, 301.0),
        }
        out, removed = reject_bounce_spikes(track)
        self.assertEqual(removed, [106, 107, 108])
        for f in (106, 107, 108):
            self.assertIsNone(out[f])
        self.assertEqual(out[101], (402.0, 301.0))
        self.assertEqual(out[131], (404.0, 300.0))

    def test_wide_window_keeps_real_motion_when_anchors_far(self):
        # Anchors themselves move a long way, so the middle points are not a spike.
        track = {
            0: (100.0, 100.0),
            10: (250.0, 140.0),
            20: (400.0, 180.0),
            30: (560.0, 220.0),
        }
        out, removed = reject_bounce_spikes(track)
        self.assertEqual(removed, [])
        self.assertEqual(out[10], (250.0, 140.0))


if __name__ == "__main__":
    unittest.main()
