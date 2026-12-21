#!/usr/bin/env python3
"""Unit tests for two-tier homography gating, pitch-bounds filtering, and stick-zone ROI recovery."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ball_homography import HomographySequence
from ball_physics_filter import (
    accept_low_conf_candidates,
    corroborate_isolated_anchors,
    filter_ball_track,
)
import ball_roi_redetect as broi


def _make_pan_homography(n_frames, pan_px_per_frame=15.0, px_per_yd=20.0):
    """Build synthetic homography where camera pans horizontally by pan_px_per_frame."""
    H = np.zeros((n_frames, 3, 3), dtype=np.float64)
    for f in range(n_frames):
        tx = pan_px_per_frame * f
        # pitch_x = (u + tx) / px_per_yd, pitch_y = v / px_per_yd
        H[f] = np.array([
            [1.0 / px_per_yd, 0.0, tx / px_per_yd],
            [0.0, 1.0 / px_per_yd, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
    return HomographySequence(H)


class TestTwoTierHomographyGating(unittest.TestCase):
    def test_corroborate_isolated_anchors_rescues_tight_neighbor(self):
        H = _make_pan_homography(20, pan_px_per_frame=10.0, px_per_yd=20.0)
        # Isolated high-conf anchor at f=10 (pitch x=50, y=30 -> u=900, v=600)
        u10, v10 = H.pitch_to_img(10, 50.0, 30.0)
        u11, v11 = H.pitch_to_img(11, 50.4, 30.1)  # 0.41 yd in 1 frame (~12 yd/s)
        track = {f: None for f in range(20)}
        track[10] = (u10, v10, 0.32)
        cands = {
            11: [(u11, v11, 0.19)],
            12: [(u11 + 400.0, v11, 0.22)],  # far FP, must be ignored
        }
        out, rescued = corroborate_isolated_anchors(
            track, cands, low_conf=0.17, high_conf=0.25, homography=H
        )
        self.assertEqual(rescued, [11])
        self.assertIsNotNone(out[11])
        self.assertIsNone(out[12])

    def test_corroborate_isolated_anchors_rejects_fast_fp(self):
        H = _make_pan_homography(20, pan_px_per_frame=0.0, px_per_yd=20.0)
        u10, v10 = H.pitch_to_img(10, 50.0, 30.0)
        u11, v11 = H.pitch_to_img(11, 55.0, 30.0)  # 5 yd in 1 frame (~150 yd/s)
        track = {f: None for f in range(20)}
        track[10] = (u10, v10, 0.30)
        cands = {11: [(u11, v11, 0.20)]}
        out, rescued = corroborate_isolated_anchors(
            track, cands, low_conf=0.17, high_conf=0.25, homography=H
        )
        self.assertEqual(rescued, [])
        self.assertIsNone(out[11])

    def test_accept_low_conf_homography_interior_and_extension(self):
        H = _make_pan_homography(30, pan_px_per_frame=18.0, px_per_yd=20.0)
        # Ball moves smoothly in pitch space: x(f) = 20 + 0.3 * f, y(f) = 25
        locked = {f: None for f in range(30)}
        for f in (5, 6, 10, 11):
            u, v = H.pitch_to_img(f, 20.0 + 0.3 * f, 25.0)
            locked[f] = (u, v, 0.45)

        cands = {}
        # Interior gap frames 7, 8, 9 + outward extension frames 12, 13
        for f in (7, 8, 9, 12, 13):
            u, v = H.pitch_to_img(f, 20.0 + 0.3 * f + 0.1, 25.0)
            cands[f] = [(u, v, 0.19)]
        # Add an outlier FP at f=14 far away
        u_fp, v_fp = H.pitch_to_img(14, 45.0, 10.0)
        cands[14] = [(u_fp, v_fp, 0.22)]

        out, added = accept_low_conf_candidates(
            locked, cands, low_conf=0.17, high_conf=0.25,
            homography=H, interior_gate_yd=0.8, ext_gate_yd=0.8,
            ext_steps=3, ext_min_hits=2,
        )
        for f in (7, 8, 9, 12, 13):
            self.assertIn(f, added)
            self.assertIsNotNone(out[f])
        self.assertNotIn(14, added)
        self.assertIsNone(out[14])

    def test_filter_ball_track_with_corroborate_singletons_preserves_anchor(self):
        H = _make_pan_homography(20, pan_px_per_frame=0.0, px_per_yd=20.0)
        u10, v10 = H.pitch_to_img(10, 40.0, 20.0)
        u11, v11 = H.pitch_to_img(11, 40.2, 20.0)
        track = {f: None for f in range(25)}
        track[2] = H.pitch_to_img(2, 10.0, 20.0) + (0.45,)
        track[3] = H.pitch_to_img(3, 10.2, 20.0) + (0.45,)
        track[10] = (u10, v10, 0.35)
        track[22] = H.pitch_to_img(22, 60.0, 20.0) + (0.45,)
        track[23] = H.pitch_to_img(23, 60.2, 20.0) + (0.45,)
        cands = {11: [(u11, v11, 0.19)]}

        out_no, _ = filter_ball_track(track, homography=H, corroborate_singletons=False)
        self.assertIsNone(out_no[10])  # dropped as isolated singleton

        out_yes, _ = filter_ball_track(
            track, low_conf_candidates=cands, low_conf=0.17,
            homography=H, corroborate_singletons=True,
        )
        self.assertIsNotNone(out_yes[10])
        self.assertIsNotNone(out_yes[11])


class TestStickZoneAndPitchBoundsROI(unittest.TestCase):
    def test_load_player_tracks_and_nearest_foot(self):
        with tempfile.TemporaryDirectory() as d:
            tp = os.path.join(d, "tracks.json")
            json.dump({
                "frames": [
                    {"frame": 5, "ids": [10, 20], "boxes": [[100, 100, 140, 200], [500, 100, 540, 200]]},
                ]
            }, open(tp, "w"))
            tracks = broi.load_player_tracks(tp)
            self.assertIn(5, tracks)
            near = broi.find_nearest_player_foot(tracks[5], (125.0, 205.0), 5, max_px=50.0)
            self.assertIsNotNone(near)
            self.assertEqual(near[0], 10)
            far = broi.find_nearest_player_foot(tracks[5], (900.0, 900.0), 5, max_px=50.0)
            self.assertIsNone(far)

    def test_pitch_bounds_rejects_off_pitch_candidates(self):
        H = _make_pan_homography(5, pan_px_per_frame=0.0, px_per_yd=10.0)
        bounds = (-2.0, 102.0, -2.0, 62.0)
        self.assertTrue(broi._in_pitch_bounds(H, 0, 500.0, 300.0, bounds))   # (50, 30) yd
        self.assertFalse(broi._in_pitch_bounds(H, 0, 1200.0, 300.0, bounds))  # (120, 30) yd
        self.assertFalse(broi._in_pitch_bounds(H, 0, 500.0, 700.0, bounds))   # (50, 70) yd

    def test_redetect_gaps_stick_zone_reacquires_ball(self):
        H = _make_pan_homography(30, pan_px_per_frame=0.0, px_per_yd=10.0)
        # Write a tiny 30-frame synthetic video
        with tempfile.TemporaryDirectory() as d:
            vp = os.path.join(d, "clip.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(vp, fourcc, 30.0, (640, 480))
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            for _ in range(30):
                vw.write(blank)
            vw.release()

            # Track has anchor at frames 2, 3 near player 7's foot at (200, 200)
            track = {f: None for f in range(30)}
            track[2] = (195.0, 200.0, 0.5)
            track[3] = (200.0, 200.0, 0.5)

            # Player 7 dribbles from x=200 to x=250 over frames 3..25
            player_tracks = {}
            for f in range(30):
                cx = 200.0 + 2.0 * max(0, f - 3)
                player_tracks[f] = [(7, [cx - 15.0, 120.0, cx + 15.0, 200.0])]

            # Mock YOLO model: returns ball near player 7's foot ONLY on frames >= 12
            call_log = []

            class FakeBoxes:
                def __init__(self, arr_xyxy, arr_conf):
                    self._xyxy = np.asarray(arr_xyxy, dtype=np.float32)
                    self._conf = np.asarray(arr_conf, dtype=np.float32)

                def __len__(self):
                    return len(self._conf)

                @property
                def xyxy(self):
                    class _A:
                        def __init__(self, a): self.a = a
                        def numpy(self): return self.a
                    return _A(self._xyxy)

                @property
                def conf(self):
                    class _A:
                        def __init__(self, a): self.a = a
                        def numpy(self): return self.a
                    return _A(self._conf)

            class FakeRes:
                def __init__(self, boxes):
                    self.boxes = boxes

            def fake_detect(model, img, px, py, W, H_img, crop_size, imgsz, conf, gate,
                            enhance, polygons, device, homography=None, frame_idx=None,
                            gate_yd=None, pitch_bounds=None):
                call_log.append(frame_idx)
                if frame_idx is not None and 12 <= frame_idx <= 16:
                    cx = 200.0 + 2.0 * (frame_idx - 3)
                    return (cx + 2.0, 200.0, 0.35)
                return None

            with mock.patch("ultralytics.YOLO", return_value=object()), \
                 mock.patch.object(broi, "_detect_in_crop", side_effect=fake_detect):
                hits, stats = broi.redetect_gaps(
                    track, vp, "dummy.pt", homography=H,
                    extend_max_steps=10, extend_max_miss=4, extend_min_hits=2,
                    adaptive_miss_step=True,
                    player_tracks=player_tracks, stick_max_steps=20, stick_step=2,
                    stick_conf=0.22, stick_zone_yd=3.0, stick_min_hits=2,
                    extend_backward=False,
                )

            self.assertGreaterEqual(stats["n_stick_hits"], 2)
            self.assertIn(13, hits)
            self.assertIn(14, hits)
            self.assertIn(15, hits)


if __name__ == "__main__":
    unittest.main()
