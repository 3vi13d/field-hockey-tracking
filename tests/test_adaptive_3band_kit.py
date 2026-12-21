import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adaptive_kit_v3 import (
    extract_box_3band_features,
    extract_box_unmasked_upper_lab,
    fit_3band_kit_model,
    has_crossing_or_jump,
    is_olive_gk_color,
    near_goal_status,
    score_3band_team,
)


class TestAdaptive3BandKit(unittest.TestCase):
    def test_extract_3band_features_separates_bands_and_masks_turf(self):
        # Green turf background (BGR)
        frame = np.full((240, 160, 3), (45, 130, 55), dtype=np.uint8)
        # Player bbox: x in [40, 120] (w=80), y in [20, 220] (h=200)
        # Upper jersey (15%..45% -> y=50..110): bright white
        frame[50:110, 55:105] = (240, 240, 240)
        # Mid shorts (48%..68% -> y=116..156): dark charcoal
        frame[116:156, 55:105] = (35, 35, 35)
        # Lower socks (70%..88% -> y=160..196): bright magenta/pink (BGR)
        frame[160:196, 55:105] = (170, 50, 235)

        fv = extract_box_3band_features(frame, [40, 20, 120, 220])
        self.assertEqual(len(fv), 12)
        up_L, up_a, up_b = fv[0:3]
        mid_L, mid_a, mid_b = fv[3:6]
        sock_L, sock_a, sock_b = fv[6:9]
        white_frac = fv[11]

        self.assertGreater(up_L, 220.0)
        self.assertLess(abs(up_a), 5.0)
        self.assertGreater(white_frac, 0.8)
        self.assertLess(mid_L, 60.0)
        # Pink socks have strong positive a* while upper jersey remains neutral
        self.assertGreater(sock_a, 40.0)

    def test_extract_3band_features_tiny_bbox_returns_nans(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        fv = extract_box_3band_features(frame, [10, 10, 12, 13])
        self.assertEqual(len(fv), 12)
        self.assertTrue(all(np.isnan(x) for x in fv))

    def test_fit_3band_weights_downweight_shared_band_and_reward_contrasting_socks(self):
        rng = np.random.default_rng(42)
        n_a, n_b = 12, 12
        # Team A: dark blue jersey, black shorts, dark blue socks
        up_a = rng.normal([125.0, 10.0, -15.0], [8.0, 3.0, 4.0], size=(n_a, 3))
        mid_a = rng.normal([80.0, 2.0, 1.0], [10.0, 3.0, 3.0], size=(n_a, 3))
        sock_a = rng.normal([120.0, 5.0, -16.0], [8.0, 3.0, 4.0], size=(n_a, 3))

        # Team B: white jersey, SAME black shorts, neon pink socks
        up_b = rng.normal([215.0, 2.0, 3.0], [8.0, 2.0, 3.0], size=(n_b, 3))
        mid_b = rng.normal([82.0, 2.0, 2.0], [10.0, 3.0, 3.0], size=(n_b, 3))
        sock_b = rng.normal([145.0, 28.0, 5.0], [8.0, 4.0, 4.0], size=(n_b, 3))

        band_feats = {
            "up": np.vstack([up_a, up_b]),
            "mid": np.vstack([mid_a, mid_b]),
            "sock": np.vstack([sock_a, sock_b]),
        }
        labels = np.array([0] * n_a + [1] * n_b)
        inliers = {0: labels == 0, 1: labels == 1}
        weights = np.full(n_a + n_b, 50.0)

        model = fit_3band_kit_model(band_feats, labels, inliers, weights, dark_cluster=0)
        self.assertEqual(model["weights"]["up"], 1.0)
        # Shared black shorts should get zero weight
        self.assertEqual(model["weights"]["mid"], 0.0)
        # Contrasting socks should receive strong adaptive weight
        self.assertGreater(model["weights"]["sock"], 0.4)

        # Shadowed white jersey (pulled near Team A on upper torso) + neon pink socks -> Team B
        score, margin, up_s, sock_s = score_3band_team(
            np.array([162.0, 4.0, -1.0]),
            np.array([80.0, 2.0, 1.0]),
            np.array([140.0, 29.0, 4.0]),
            model,
        )
        self.assertLess(up_s, 0.0)
        self.assertGreater(score, 0.0)
        self.assertGreater(sock_s, 0.7)

        # Missing socks (NaN) degrades gracefully to upper band
        score_ns, margin_ns, _, sock_ns = score_3band_team(
            np.array([125.0, 10.0, -15.0]),
            np.array([80.0, 2.0, 1.0]),
            np.array([np.nan, np.nan, np.nan]),
            model,
        )
        self.assertLess(score_ns, -0.8)
        self.assertEqual(sock_ns, 0.0)

        # Triangle-inequality bound: extreme outlier colour stays within [-1, +1]
        score_out, _, _, _ = score_3band_team(
            np.array([500.0, 500.0, 500.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([-500.0, -500.0, -500.0]),
            model,
        )
        self.assertGreaterEqual(score_out, -1.0)
        self.assertLessEqual(score_out, 1.0)

    def test_has_crossing_or_jump_blocks_isolated_shadow_and_allows_crossing(self):
        # Smooth isolated track moving horizontally (no other tracks nearby)
        by_isolated = {}
        obs = []
        for fi in range(60):
            x = 100.0 + fi * 2.0
            by_isolated[fi] = [{"track_id": 1, "bbox": [x, 100.0, x + 40.0, 200.0]}]
            obs.append((fi, 0, 0.9, 100.0))
        self.assertFalse(has_crossing_or_jump(obs, 30, by_isolated, tid=1))

        # Add an overlapping opponent track at frame 28 -> crossing detected
        by_cross = {fi: list(v) for fi, v in by_isolated.items()}
        by_cross[28].append({"track_id": 2, "bbox": [160.0, 102.0, 200.0, 202.0]})
        self.assertTrue(has_crossing_or_jump(obs, 30, by_cross, tid=1))

        # Temporal gap >= 3 frames near cut -> jump detected
        obs_gap = [(fi if fi < 30 else fi + 5, 0, 0.9, 100.0) for fi in range(60)]
        by_gap = {o[0]: [{"track_id": 1, "bbox": [100.0 + k * 2.0, 100.0, 140.0 + k * 2.0, 200.0]}] for k, o in enumerate(obs_gap)}
        self.assertTrue(has_crossing_or_jump(obs_gap, 30, by_gap, tid=1))


class TestOliveGoalkeeperDetection(unittest.TestCase):
    # Dark outfield team centroid (blue home kit) and light team centroid (white away kit)
    CENT_DARK = np.array([132.7, 11.0, -8.1])

    def test_dark_olive_near_goal_keeper_is_detected(self):
        # Dark olive / forest-green smock: unmasked upper torso on the green side of a*, b* near neutral
        olive = [79.0, -3.0, -1.0]
        self.assertTrue(is_olive_gk_color(olive, self.CENT_DARK))
        # Same keeper standing in front of the goal mouth (x ~ 99 yd) -> confirmed near goal
        near = [(99.0, 15.0), (98.6, 15.4), (99.2, 14.9), (97.8, 16.0)]
        self.assertIs(near_goal_status(near), True)
        # Left goal mouth is also near a goal
        self.assertIs(near_goal_status([(2.0, 28.0), (1.5, 29.0), (2.4, 28.5)]), True)

        # The turf mask removes olive pixels, so the unmasked median must keep the smock colour
        frame = np.full((240, 160, 3), (45, 130, 55), dtype=np.uint8)
        olive_bgr = cv2.cvtColor(np.uint8([[[79, 125, 127]]]), cv2.COLOR_Lab2BGR)[0, 0].tolist()
        frame[50:110, 60:100] = olive_bgr
        fv, unmasked = extract_box_3band_features(frame, [40, 20, 120, 220], return_unmasked=True)
        self.assertEqual(len(fv), 12)
        standalone = extract_box_unmasked_upper_lab(frame, [40, 20, 120, 220])
        np.testing.assert_allclose(unmasked, standalone)
        self.assertLess(unmasked[1], 1.5)

    def test_dark_blue_outfielder_is_not_olive_keeper(self):
        # Midfield dark-blue outfielder: positive a* (red side) -> not an olive keeper
        self.assertFalse(is_olive_gk_color([125.0, 10.0, -15.0], self.CENT_DARK))
        # Shadowed dark-blue outfielder near a goal keeps a yellow-leaning b* -> not an olive keeper
        self.assertFalse(is_olive_gk_color([86.0, -1.0, 3.0], self.CENT_DARK))
        # Strongly blue torso (very negative b*) -> not an olive keeper
        self.assertFalse(is_olive_gk_color([125.0, 1.0, -18.0], self.CENT_DARK))
        # Light kit -> not a dark keeper smock
        self.assertFalse(is_olive_gk_color([206.0, -1.0, 0.0], self.CENT_DARK))
        # Olive colour at midfield is never a goalkeeper
        midfield = [(50.0, 30.0), (48.0, 31.0), (52.0, 29.0), (49.5, 30.5)]
        self.assertIs(near_goal_status(midfield), False)
        # No usable homography -> unconfirmed (None), so the olive rule must not fire
        self.assertIsNone(near_goal_status(None))
        self.assertIsNone(near_goal_status([(240.0, 826.0), (250.0, 800.0), (230.0, 810.0)]))


if __name__ == "__main__":
    unittest.main()
