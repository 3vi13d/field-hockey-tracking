import json
import os
import sys
import tempfile
import unittest

import numpy as np

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from pre_delivery_qa_gate import check_duplicates, check_render, run_gate
from qa_checks import (
    check_lock_lost_ball,
    check_team_a_name_once_per_frame,
    check_team_box_outside_pitch,
)


def _write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)


class TestQaGate(unittest.TestCase):
    def test_duplicate_boxes_fail(self):
        tracks = {"frames": [{
            "win_frame": 0,
            "tracks": [
                {"track_id": 1, "bbox": [10, 10, 50, 90], "team": "A", "conf": 0.9},
                {"track_id": 2, "bbox": [12, 12, 52, 92], "team": "A", "conf": 0.9},
            ],
        }]}
        result = check_duplicates(tracks)
        self.assertEqual(result["status"], "FAIL")
        self.assertGreater(result["duplicate_pairs"], 0)

    def test_clean_separated_boxes_pass_duplicates(self):
        tracks = {"frames": [{
            "win_frame": 0,
            "tracks": [
                {"track_id": 1, "bbox": [10, 10, 50, 90], "team": "A", "conf": 0.9},
                {"track_id": 2, "bbox": [200, 10, 240, 90], "team": "B", "conf": 0.9},
            ],
        }]}
        self.assertEqual(check_duplicates(tracks)["status"], "PASS")

    def test_once_per_frame_duplicate_number_fails(self):
        tracks = {"frames": [{
            "win_frame": 3,
            "tracks": [
                {"track_id": 1, "bbox": [10, 10, 50, 90], "team": "A", "conf": 0.9,
                 "roster_confirmed": True, "confirmed_jersey": "7",
                 "roster_profile": {"jersey_number": "7", "player_name": "player_01", "team": "A"}},
                {"track_id": 2, "bbox": [200, 10, 240, 90], "team": "A", "conf": 0.9,
                 "roster_confirmed": True, "confirmed_jersey": "7",
                 "roster_profile": {"jersey_number": "7", "player_name": "player_01", "team": "A"}},
            ],
        }]}
        result = check_team_a_name_once_per_frame(tracks, None)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["duplicate_name_frames"], 1)

    def test_staff_box_fails_outside_pitch_check(self):
        tracks = {"frames": [{
            "win_frame": 0,
            "tracks": [{"track_id": 9, "bbox": [10, 10, 40, 80], "team": "A", "conf": 0.9, "staff": True}],
        }]}
        self.assertEqual(check_team_box_outside_pitch(tracks)["status"], "FAIL")

    def test_lock_lost_low_conf_ball_fails(self):
        ball = {"frames": [{"frame": 0, "ball": [10, 10], "conf": 0.2}]}
        valid = np.array([False])
        self.assertEqual(check_lock_lost_ball(ball, valid)["status"], "FAIL")

    def test_render_sanity_flags_empty_tracks(self):
        tracks = {"frames": [{"win_frame": 0, "tracks": []}]}
        ball = {"frames": [{"frame": 0, "ball": [1, 1]}]}
        result = check_render(tracks, ball)
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(any("no boxes" in p for p in result["problems"]))

    def test_run_gate_on_synthetic_clip(self):
        with tempfile.TemporaryDirectory() as td:
            tracks = {"frames": [
                {"win_frame": i, "tracks": [
                    {"track_id": 1, "bbox": [100, 100, 140, 200], "team": "A", "conf": 0.9},
                    {"track_id": 2, "bbox": [300, 110, 340, 210], "team": "B", "conf": 0.9},
                ]}
                for i in range(8)
            ]}
            ball = {"fps": 30.0, "frames": [
                {"frame": i, "ball": [220.0 + i, 180.0], "conf": 0.8} for i in range(8)
            ]}
            H = np.stack([np.eye(3) for _ in range(8)])
            valid = np.ones(8, dtype=bool)
            tp = os.path.join(td, "tracks.json")
            bp = os.path.join(td, "ball.json")
            hp = os.path.join(td, "pitch_H.npz")
            _write_json(tp, tracks)
            _write_json(bp, ball)
            np.savez(hp, H_img_to_pitch_yd=H, valid_mask=valid)
            report = run_gate(tp, bp, hp)
            self.assertIn(report["overall"], ("PASS", "FAIL"))
            self.assertIn("duplicate_stacked_boxes", report["checks"])
            self.assertIn("team_a_name_once_per_frame", report["checks"])
            self.assertEqual(report["checks"]["duplicate_stacked_boxes"]["status"], "PASS")
            self.assertEqual(report["checks"]["team_a_name_once_per_frame"]["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
