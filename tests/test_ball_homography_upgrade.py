import os
import sys
import tempfile
import unittest
import numpy as np

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, SRC)

from ball_homography import HomographySequence, load_homography
from render_overlay import compute_trail_segments
from ball_physics_filter import (
    filter_ball_track,
    filter_speed_and_relock,
    interpolate_short_gaps,
    reject_bounce_spikes,
)
from ball_roi_redetect import build_gap_targets


def make_pan_homographies(n_frames, cam_x_fn, px_per_yd=20.0):
    """Build synthetic image-to-pitch (yards) homographies for a horizontal camera pan.

    Pitch coordinate wx = (u + cam_x(t)) / px_per_yd, wy = v / px_per_yd.
    So as cam_x(t) increases (camera pans right), a stationary turf point moves left in image pixels.
    """
    H = np.zeros((n_frames, 3, 3), dtype=np.float64)
    for t in range(n_frames):
        cx = float(cam_x_fn(t))
        H[t] = np.array([
            [1.0 / px_per_yd, 0.0, cx / px_per_yd],
            [0.0, 1.0 / px_per_yd, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
    return H


class TestTurfPinnedBallTrail(unittest.TestCase):
    def test_synthetic_camera_pan_keeps_trail_behind_ball(self):
        # Camera pans right at 30 px/frame; ball moves right on turf at 10 px/frame (0.5 yd/frame = 15 yd/s).
        # In raw screen pixels: u(t) = u0 + 10*t - 30*t = u0 - 20*t (ball appears to move LEFT on screen!).
        px_per_yd = 20.0
        H = make_pan_homographies(20, lambda t: 30.0 * t, px_per_yd=px_per_yd)
        hseq = HomographySequence(H)

        pts = []
        for t in range(11):
            wx = 20.0 + 0.5 * t  # moving right on turf (+0.5 yd/frame)
            wy = 25.0
            u, v = hseq.pitch_to_img(t, wx, wy)
            pts.append((t, u, v))

        cur_f = 10
        cur_u, cur_v = pts[-1][1], pts[-1][2]

        # Without homography, raw historical pixels are to the RIGHT of current ball (ahead of turf motion!)
        raw_segs = compute_trail_segments(pts, current_frame=cur_f, homography=None)
        self.assertGreater(len(raw_segs), 0)
        self.assertGreater(raw_segs[0][0][0], cur_u)

        # With homography, every historical point is reprojected onto frame 10 BEHIND the ball (to the LEFT)
        turf_segs = compute_trail_segments(pts, current_frame=cur_f, homography=hseq)
        self.assertEqual(len(turf_segs), len(pts) - 1)
        for (p1, p2, _age) in turf_segs:
            self.assertLess(p1[0], p2[0])
            self.assertLessEqual(p2[0], cur_u + 1e-6)
        # First point (t=0) moved 5.0 yards = 100 px behind current ball on turf
        self.assertAlmostEqual(cur_u - turf_segs[0][0][0], 100.0, places=4)

    def test_missing_or_degenerate_homography_falls_back_cleanly(self):
        H = make_pan_homographies(10, lambda t: 25.0 * t)
        valid = np.ones(10, dtype=bool)
        valid[3] = False  # invalid frame k
        H[5] = np.zeros((3, 3), dtype=np.float64)  # singular/degenerate
        hseq = HomographySequence(H, valid_mask=valid)

        self.assertFalse(hseq.is_valid(3))
        self.assertFalse(hseq.is_valid(5))

        pts = [(2, 500.0, 300.0), (3, 490.0, 300.0), (4, 480.0, 300.0)]
        proj = hseq.project_trail_points(pts, current_frame=4)
        self.assertTrue(proj[0][3])   # frame 2 projected
        self.assertFalse(proj[1][3])  # frame 3 fell back to raw
        self.assertEqual((proj[1][1], proj[1][2]), (490.0, 300.0))
        self.assertTrue(proj[2][3])   # frame 4 projected

        # If current frame is invalid (frame 5), all points fall back to raw screen coordinates
        proj_bad_cur = hseq.project_trail_points(pts, current_frame=5)
        for raw, out in zip(pts, proj_bad_cur):
            self.assertFalse(out[3])
            self.assertEqual((out[1], out[2]), (raw[1], raw[2]))

    def test_load_homography_meters_fallback(self):
        H_m = np.tile(np.eye(3), (3, 1, 1))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "pitch_H.npz")
            np.savez(p, H_img_to_pitch_m=H_m, valid_mask=np.array([True, True, False]))
            hseq = load_homography(p)
            self.assertTrue(hseq.is_valid(0))
            self.assertFalse(hseq.is_valid(2))
            wx, wy = hseq.img_to_pitch(0, 0.9144, 1.8288)
            self.assertAlmostEqual(wx, 1.0, places=4)
            self.assertAlmostEqual(wy, 2.0, places=4)


class TestHomographyAwarePhysicsFilter(unittest.TestCase):
    def test_fast_camera_pan_preserved_in_pitch_space(self):
        # Camera pans at 110 px/frame (> 85 px/frame screen-space max_speed!), while ball moves gently at 10 yd/s.
        H = make_pan_homographies(20, lambda t: 110.0 * t, px_per_yd=20.0)
        hseq = HomographySequence(H)
        track = {}
        for t in range(15):
            wx = 40.0 + (10.0 / 29.97) * t
            wy = 30.0
            u, v = hseq.pitch_to_img(t, wx, wy)
            track[t] = (u, v, 0.65)

        # Raw screen-space filter rejects everything because screen speed is ~103 px/frame > 85
        out_raw, rem_raw = filter_speed_and_relock(track, max_speed=85.0, homography=None)
        self.assertGreater(len(rem_raw), 10)

        # Homography-aware filter keeps all 15 frames cleanly
        out_h, rem_h = filter_speed_and_relock(track, max_speed=85.0, homography=hseq, fps=29.97, max_pitch_speed=55.0)
        self.assertEqual(rem_h, [])
        self.assertEqual(sum(1 for v in out_h.values() if v is not None), 15)

    def test_pitch_space_teleport_still_rejected(self):
        H = make_pan_homographies(12, lambda t: 5.0 * t, px_per_yd=20.0)
        hseq = HomographySequence(H)
        track = {}
        for t in range(10):
            wx = 20.0 + 0.3 * t
            wy = 25.0
            if t == 5:
                wx += 35.0  # 35-yard single-frame teleport (~1050 yd/s)
            u, v = hseq.pitch_to_img(t, wx, wy)
            track[t] = (u, v, 0.7)

        out, stats = filter_ball_track(track, homography=hseq, fps=29.97, max_pitch_speed=55.0, interp_max_gap=0)
        self.assertIsNone(out[5])
        self.assertGreaterEqual(stats["n_removed_speed"] + stats["n_removed_spike"], 1)

    def test_pitch_space_interpolation_under_accelerating_pan(self):
        # Quadratic camera pan: cam_x(t) = 10 * t^2.
        # Ball moves linearly on turf: wx(t) = 30.0 + 0.2 * t, wy = 20.0.
        # Missing frames 2, 3, 4 between anchors 1 and 5.
        H = make_pan_homographies(8, lambda t: 10.0 * t * t, px_per_yd=20.0)
        hseq = HomographySequence(H)
        track = {t: None for t in range(7)}
        for t in (0, 1, 5, 6):
            u, v = hseq.pitch_to_img(t, 30.0 + 0.2 * t, 20.0)
            track[t] = (u, v, 0.8)

        out, filled = interpolate_short_gaps(track, max_gap=6, homography=hseq, fps=29.97, max_pitch_speed=35.0)
        self.assertEqual(filled, [2, 3, 4])
        for t in (2, 3, 4):
            true_u, true_v = hseq.pitch_to_img(t, 30.0 + 0.2 * t, 20.0)
            self.assertAlmostEqual(out[t][0], true_u, places=3)
            self.assertAlmostEqual(out[t][1], true_v, places=3)

    def test_build_gap_targets_uses_pitch_projection(self):
        H = make_pan_homographies(8, lambda t: 15.0 * t * t, px_per_yd=20.0)
        hseq = HomographySequence(H)
        track = {t: None for t in range(7)}
        for t in (1, 5):
            u, v = hseq.pitch_to_img(t, 25.0 + 0.25 * t, 30.0)
            track[t] = (u, v, 0.7)

        targets = build_gap_targets(track, max_gap=10, homography=hseq, fps=29.97, max_pitch_speed=40.0)
        self.assertEqual(sorted(targets.keys()), [2, 3, 4])
        for t in (2, 3, 4):
            true_u, true_v = hseq.pitch_to_img(t, 25.0 + 0.25 * t, 30.0)
            self.assertAlmostEqual(targets[t][0], true_u, places=3)
            self.assertAlmostEqual(targets[t][1], true_v, places=3)


if __name__ == "__main__":
    unittest.main()
