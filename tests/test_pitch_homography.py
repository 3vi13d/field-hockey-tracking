"""Unit tests for the white-line pitch homography, 100 x 60 yd pitch geometry and off-pitch filter."""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import pitch_homography as ph  # noqa: E402


def synthetic_pitch_to_image():
    """A broadcast-like view (5-yard lines about 100 px apart at the far sideline, as in real clips):
    pitch yards (X right, Y toward the far sideline) -> 1920x1080 pixels."""
    src = np.array([[0, 0], [100, 0], [100, 53.3333], [0, 53.3333]], np.float32)
    dst = np.array([[-1450, 1500], [3350, 1500], [1950, 330], [-30, 330]], np.float32)
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def render_synthetic_frame(H_yd_to_img):
    """Green turf with painted white 5-yard lines, both football sidelines and 1-yard hash dashes."""
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[:] = (40, 120, 40)

    def line(p0, p1, thickness=3):
        a, b = ph.project_pts(H_yd_to_img, np.array([p0, p1], np.float64))
        cv2.line(img, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), (245, 245, 245), thickness, cv2.LINE_AA)

    for x in range(0, 105, 5):
        line((x, -6.0), (x, 60.0))
    line((-10.0, 0.0), (110.0, 0.0))
    line((-10.0, ph.FB_W_YD), (110.0, ph.FB_W_YD))
    for y in (ph.Y_NEAR_HASH_YD, ph.Y_FAR_HASH_YD):
        for x in range(1, 100):
            if x % 5:
                line((x - 0.35, y), (x + 0.35, y), 3)
    # non-turf surround above the far sideline, as in a sideline broadcast view
    far_v = int(round(ph.project_pts(H_yd_to_img, np.array([[50.0, ph.FB_W_YD]]))[0][1]))
    img[: max(0, far_v - 25)] = (60, 60, 60)
    return img


class TestGeometry(unittest.TestCase):
    def test_pitch_constants(self):
        self.assertAlmostEqual(ph.FH_X_MAX_YD - ph.FH_X_MIN_YD, 100.0)
        self.assertAlmostEqual(ph.FH_Y_MAX_YD - ph.FH_Y_MIN_YD, 60.0)
        self.assertAlmostEqual(ph.FH_Y_MIN_YD, -10.0 / 3.0, places=4)
        self.assertAlmostEqual(ph.FH_Y_MAX_YD, 56.6667, places=4)
        self.assertAlmostEqual(ph.FB_W_YD, 160.0 / 3.0)
        self.assertAlmostEqual(ph.Y_FAR_HASH_YD - ph.Y_NEAR_HASH_YD, 160.0 / 9.0)
        self.assertAlmostEqual(ph.GOAL_CENTER_Y_YD, 80.0 / 3.0)
        self.assertEqual((ph.GOAL_HALF_W_YD, ph.CIRCLE_INNER_R_YD, ph.CIRCLE_OUTER_R_YD), (2.0, 16.0, 21.0))
        # the goal sits centred between the field hockey sidelines
        self.assertAlmostEqual(ph.GOAL_CENTER_Y_YD - ph.FH_Y_MIN_YD, ph.FH_Y_MAX_YD - ph.GOAL_CENTER_Y_YD)

    def test_yard_metre_conversion(self):
        self.assertAlmostEqual(ph.yards_to_metres(100.0), 91.44)
        self.assertAlmostEqual(ph.yards_to_metres(60.0), 54.864)
        self.assertAlmostEqual(ph.metres_to_yards(0.9144), 1.0)
        np.testing.assert_allclose(ph.metres_to_yards(ph.yards_to_metres([0.0, 5.0, 25.0])), [0.0, 5.0, 25.0])
        H_yd = np.array([[0.05, 0.5, -200.0], [0.05, -0.2, 250.0], [-6e-4, 1e-2, 1.0]])
        H_m = ph.pitch_yd_to_m_H(H_yd)
        pts = np.array([[300.0, 700.0], [1500.0, 400.0]])
        np.testing.assert_allclose(ph.project_pts(H_m, pts), ph.project_pts(H_yd, pts) * ph.YD_TO_M, atol=1e-9)

    def test_pitch_polygon_corners(self):
        poly = ph.pitch_polygon_yd()
        self.assertEqual(poly.shape, (4, 2))
        self.assertAlmostEqual(poly[:, 0].max() - poly[:, 0].min(), 100.0)
        self.assertAlmostEqual(poly[:, 1].max() - poly[:, 1].min(), 60.0)
        wide = ph.pitch_polygon_yd(1.5)
        self.assertAlmostEqual(wide[:, 0].max() - wide[:, 0].min(), 103.0)
        self.assertAlmostEqual(wide[:, 1].max() - wide[:, 1].min(), 63.0)


class TestWhiteLineSolver(unittest.TestCase):
    def setUp(self):
        self.H_yd_to_img = synthetic_pitch_to_image()
        self.H_img_to_yd = np.linalg.inv(self.H_yd_to_img)

    def test_projection_round_trip(self):
        pitch = np.array([[0.0, 0.0], [25.0, 17.7778], [50.0, 26.6667], [75.0, 53.3333]])
        img = ph.project_pts(self.H_yd_to_img, pitch)
        np.testing.assert_allclose(ph.project_pts(self.H_img_to_yd, img), pitch, atol=1e-9)

    def test_line_pixel_residuals_exact_and_offset(self):
        pitch_lines = np.array([[1.0, 0.0, -25.0], [0.0, 1.0, -ph.FB_W_YD], [1.0, 0.0, -50.0]])
        on_line = ph.project_pts(self.H_yd_to_img, np.array([[25.0, 10.0], [40.0, ph.FB_W_YD], [50.0, 30.0]]))
        r = ph.line_pixel_residuals(self.H_img_to_yd, on_line, pitch_lines)
        np.testing.assert_allclose(r, 0.0, atol=1e-6)
        # move each point 3 px along the image normal of its own line
        l_img = pitch_lines @ self.H_img_to_yd
        normals = l_img[:, :2] / np.linalg.norm(l_img[:, :2], axis=1, keepdims=True)
        r2 = ph.line_pixel_residuals(self.H_img_to_yd, on_line + 3.0 * normals, pitch_lines)
        np.testing.assert_allclose(np.abs(r2), 3.0, atol=1e-6)

    def test_refine_recovers_perturbed_homography(self):
        frame = render_synthetic_frame(self.H_yd_to_img)
        perturb = np.array([[1.0, 0.0, 4.0], [0.0, 1.0, -3.0], [0.0, 0.0, 1.0]])
        H_init = self.H_img_to_yd @ perturb  # image shifted by a few pixels before mapping
        before = ph.evaluate_frame_white_line_error(frame, H_init)
        H_ref, stats = ph.refine_homography_to_lines(frame, H_init, search_schedule=(12, 6))
        after = ph.evaluate_frame_white_line_error(frame, H_ref)
        self.assertGreater(before["median_px"], 2.0)
        self.assertLess(after["median_px"], 1.0, (before, after, stats))
        self.assertGreaterEqual(stats["n_inliers_5px"], 20)
        # projected pitch points land within about 1 px of the true projection
        check = np.array([[10.0, 5.0], [50.0, 26.6667], [90.0, 50.0]])
        truth = ph.project_pts(self.H_yd_to_img, check)
        got = ph.project_pts(np.linalg.inv(H_ref), check)
        self.assertLess(float(np.max(np.linalg.norm(got - truth, axis=1))), 3.5)
        self.assertLess(float(np.mean(np.linalg.norm(got - truth, axis=1))),
                        float(np.mean(np.linalg.norm(ph.project_pts(np.linalg.inv(H_init), check) - truth, axis=1))))


class TestOffPitchFilter(unittest.TestCase):
    # points in pitch yards: (name, X, Y)
    ON_PITCH = [(50.0, 26.6667), (5.0, 10.0), (98.0, 50.0)]
    HIT_IN = [(40.0, ph.FH_Y_MAX_YD + 0.8), (60.0, ph.FH_Y_MIN_YD - 1.0)]  # just outside a sideline
    OFF_PITCH = [(30.0, 70.0), (45.0, -12.0), (-6.0, 26.0), (107.0, 30.0)]  # far track, near bench, behind goals

    def _tracks(self):
        boxes = []
        for i, (x, y) in enumerate(self.ON_PITCH + self.HIT_IN + self.OFF_PITCH):
            boxes.append({"track_id": i, "bbox": [100.0 * i, 100.0, 100.0 * i + 40.0, 200.0],
                          "pitch_yd": [x, y]})
        return {"frames": [{"win_frame": 0, "tracks": boxes}]}

    def _kept_ids(self, margin):
        out, summary = ph.filter_off_pitch_tracks(self._tracks(), None, margin)
        return [t["track_id"] for t in out["frames"][0]["tracks"]], summary

    def test_with_margin_keeps_players_and_hit_ins(self):
        kept, summary = self._kept_ids(1.5)
        self.assertEqual(kept, [0, 1, 2, 3, 4])
        self.assertEqual(summary["boxes_removed"], 4)
        self.assertEqual(summary["dropped_by_region"], {
            "beyond_far_sideline": 1, "beyond_near_sideline": 1,
            "behind_left_goal": 1, "behind_right_goal": 1})

    def test_without_margin_drops_hit_ins_but_keeps_players(self):
        kept, summary = self._kept_ids(0.0)
        self.assertEqual(kept, [0, 1, 2])
        self.assertEqual(summary["boxes_removed"], 6)

    def test_projects_foot_points_from_homography(self):
        H_img_to_yd = np.linalg.inv(synthetic_pitch_to_image())
        H_yd_to_img = synthetic_pitch_to_image()
        wanted = [(50.0, 26.0), (30.0, 72.0), (-8.0, 20.0)]
        boxes = []
        for i, p in enumerate(wanted):
            u, v = ph.project_pts(H_yd_to_img, np.array([p]))[0]
            boxes.append({"track_id": i, "bbox": [u - 20.0, v - 80.0, u + 20.0, v]})
        tracks = {"frames": [{"win_frame": 0, "tracks": boxes}]}
        proj = ph.project_tracks_to_pitch(tracks, H_img_to_yd[None])
        for t, p in zip(proj["frames"][0]["tracks"], wanted):
            np.testing.assert_allclose(t["pitch_yd"], p, atol=1e-3)
            np.testing.assert_allclose(t["pitch_xy_m"], np.array(p) * ph.YD_TO_M, atol=1e-3)
        out, summary = ph.filter_off_pitch_tracks(tracks, H_img_to_yd[None], 1.5)
        self.assertEqual([t["track_id"] for t in out["frames"][0]["tracks"]], [0])
        self.assertEqual(summary["boxes_before"], 3)
        self.assertNotIn("pitch_yd", tracks["frames"][0]["tracks"][0])  # input not mutated

    def test_missing_pitch_coordinates_raise(self):
        with self.assertRaises(ValueError):
            ph.filter_off_pitch_tracks({"frames": [{"tracks": [{"bbox": [0, 0, 1, 1]}]}]}, None)


class TestShootingCircle(unittest.TestCase):
    def test_left_circle(self):
        cy = ph.GOAL_CENTER_Y_YD
        pts = np.array([
            [1.0, cy],            # in front of the goal mouth
            [15.9, cy],           # just inside the top of the D
            [16.1, cy],           # just outside the top of the D
            [10.0, cy - 2.0 - 11.9],  # inside quarter circle around the left post
            [10.0, cy - 2.0 - 13.0],  # outside that quarter circle
            [-0.5, cy],           # behind the goal line
            [8.0, cy + 2.0 + 16.5],   # wide of the D
        ])
        np.testing.assert_array_equal(ph.in_shooting_circle(pts, "left"),
                                      [True, True, False, True, False, False, False])

    def test_right_circle_is_mirrored(self):
        cy = ph.GOAL_CENTER_Y_YD
        left = np.array([[1.0, cy], [12.0, cy + 9.0], [16.1, cy], [30.0, cy]])
        right = left.copy()
        right[:, 0] = 100.0 - left[:, 0]
        np.testing.assert_array_equal(ph.in_shooting_circle(right, "right"), ph.in_shooting_circle(left, "left"))
        np.testing.assert_array_equal(ph.in_shooting_circle(left, "right"), [False, False, False, False])

    def test_bad_end_raises(self):
        with self.assertRaises(ValueError):
            ph.in_shooting_circle([[1.0, 26.0]], "middle")




class TestGeometricValidationGates(unittest.TestCase):
    def setUp(self):
        self.H_yd_to_img = synthetic_pitch_to_image()
        self.H_img_to_yd = np.linalg.inv(self.H_yd_to_img)
        self.frame = render_synthetic_frame(self.H_yd_to_img)
        self.tophat, self.white, self.turf = ph.compute_line_maps(self.frame)

    def test_is_valid_pitch_homography_checks(self):
        self.assertTrue(ph.is_valid_pitch_homography(self.H_img_to_yd, 1920, 1080))
        self.assertFalse(ph.is_valid_pitch_homography(None, 1920, 1080))
        self.assertFalse(ph.is_valid_pitch_homography(np.zeros((3, 3)), 1920, 1080))
        # Flip X sign -> moving right decreases pitch X -> invalid
        H_flip = np.diag([-1.0, 1.0, 1.0]) @ self.H_img_to_yd
        self.assertFalse(ph.is_valid_pitch_homography(H_flip, 1920, 1080))
        # Excessive jump vs prev_H -> invalid
        H_jump = np.array([[1.0, 0.0, 30.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) @ self.H_img_to_yd
        self.assertFalse(ph.is_valid_pitch_homography(H_jump, 1920, 1080, prev_H=self.H_img_to_yd, max_jump_yd=10.0))
        # Anisotropic Y compression vs prev_H -> rejected by max_aspect_ratio
        H_aniso = np.array([[1.0, 0.0, 0.0], [0.0, 1.6, 0.0], [0.0, 0.0, 1.0]]) @ self.H_img_to_yd
        self.assertFalse(ph.is_valid_pitch_homography(H_aniso, 1920, 1080, prev_H=self.H_img_to_yd, max_aspect_ratio=1.2))

    def test_yard_spacing_rejects_2x_horizontal_stretch(self):
        self.assertTrue(ph.has_valid_yard_spacing(self.tophat, self.white, self.H_img_to_yd, 1920, 1080))
        # Compress pitch X by 0.5x so real 5-yd lines land every 2.5 model yards
        H_half_x = np.array([[0.5, 0.0, 25.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) @ self.H_img_to_yd
        self.assertFalse(ph.has_valid_yard_spacing(self.tophat, self.white, H_half_x, 1920, 1080))

    def test_far_sideline_boundary_rejects_drifted_y(self):
        self.assertTrue(ph.has_valid_far_sideline_boundary(self.turf, self.H_img_to_yd, 1920, 1080))
        # Shift pitch Y up by 20 yd so projected Y=53.33 sinks deep into the middle of the green turf
        H_sunk = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 20.0], [0.0, 0.0, 1.0]]) @ self.H_img_to_yd
        self.assertFalse(ph.has_valid_far_sideline_boundary(self.turf, H_sunk, 1920, 1080))

    def test_yard_line_alignment_rejects_diagonal_shear(self):
        self.assertTrue(ph.has_valid_yard_line_alignment(self.tophat, self.white, self.H_img_to_yd, 1920, 1080))
        # Shear X as a function of Y so projected 5-yd lines slant diagonally across real vertical lines
        H_sheared = np.array([[1.0, 0.45, -12.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) @ self.H_img_to_yd
        self.assertFalse(ph.has_valid_yard_line_alignment(self.tophat, self.white, H_sheared, 1920, 1080))

    def test_near_sideline_stop_rejects_y_compression(self):
        # Render a view where Y=0 is off-screen at the bottom and 5-yd lines run all the way across turf
        self.assertTrue(ph.has_valid_near_sideline_stop(self.white, self.turf, self.H_img_to_yd, 1920, 1080, tophat=self.tophat))
        # Compress Y around far sideline Y=53.33 by 1.6x so projected Y=0 climbs onto the near hash row
        # where real 5-yd lines continue straight past projected Y=0 on green turf
        fb_w = ph.FB_W_YD
        T_comp = np.array([[1.0, 0.0, 0.0], [0.0, 1.6, fb_w * (1.0 - 1.6)], [0.0, 0.0, 1.0]])
        H_compressed = T_comp @ self.H_img_to_yd
        self.assertFalse(ph.has_valid_near_sideline_stop(self.white, self.turf, H_compressed, 1920, 1080, tophat=self.tophat))


class TestKeyframeBankAndFailSafeFilter(unittest.TestCase):
    def test_keyframe_bank_add_and_relocalize(self):
        H_yd_to_img = synthetic_pitch_to_image()
        H_img_to_yd = np.linalg.inv(H_yd_to_img)
        frame = render_synthetic_frame(H_yd_to_img)
        # Add deterministic static background texture above the far sideline so ORB has rich features
        rng = np.random.default_rng(42)
        for _ in range(180):
            x = int(rng.integers(50, 1870))
            y = int(rng.integers(40, 290))
            cv2.rectangle(frame, (x, y), (x + 16, y + 12), (220, 220, 220), -1)
        gray_s = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (960, 540))

        bank = ph.KeyframeBank(flow_scale=0.5)
        self.assertTrue(bank.add(0, gray_s, H_img_to_yd, 0.8, 1920, 1080))
        self.assertEqual(len(bank.entries), 1)
        # Adding the same view with worse error is ignored
        self.assertFalse(bank.add(15, gray_s, H_img_to_yd, 1.2, 1920, 1080))

        # Pan the synthetic frame horizontally by 40 px and verify relocalize recovers locked H
        M_pan = np.array([[1.0, 0.0, 40.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        panned = cv2.warpAffine(frame, M_pan, (1920, 1080), borderMode=cv2.BORDER_REPLICATE)
        gray_p = cv2.resize(cv2.cvtColor(panned, cv2.COLOR_BGR2GRAY), (960, 540))
        H_rec, st_rec, kf_src, line_locked = bank.relocalize(panned, gray_p, 1920, 1080, last_valid_H=H_img_to_yd)
        self.assertIsNotNone(H_rec)
        self.assertEqual(kf_src, 0)
        self.assertTrue(line_locked)
        self.assertLess(st_rec["median_px"], 2.0)

    def test_filter_off_pitch_fails_safe_on_invalid_mask(self):
        tracks = {
            "frames": [
                {
                    "win_frame": 0,
                    "tracks": [
                        {"track_id": 1, "bbox": [10, 10, 40, 80], "pitch_yd": [50.0, 26.0]},
                        {"track_id": 2, "bbox": [50, 10, 80, 80], "pitch_yd": [50.0, -15.0]},
                    ],
                },
                {
                    "win_frame": 1,
                    "tracks": [
                        {"track_id": 3, "bbox": [10, 10, 40, 80], "pitch_yd": [50.0, -15.0]},
                    ],
                },
            ]
        }
        valid_mask = np.array([True, False], dtype=bool)
        out, summary = ph.filter_off_pitch_tracks(tracks, None, margin_yd=1.5, valid_mask=valid_mask)
        # Frame 0 (valid=True) drops off-pitch track 2; Frame 1 (valid=False) keeps track 3 fail-safe
        self.assertEqual([t["track_id"] for t in out["frames"][0]["tracks"]], [1])
        self.assertEqual([t["track_id"] for t in out["frames"][1]["tracks"]], [3])
        self.assertEqual(summary["boxes_removed"], 1)
        self.assertEqual(summary["frames_skipped_invalid_homography"], 1)


if __name__ == "__main__":
    unittest.main()
