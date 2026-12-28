import os
import sys
import unittest

import numpy as np

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from camera_pan import apply_camera_pan, build_pan_cache, recheck_jump_cut, rejoin_pan_cuts
from split_tracks import JUMP_MARGIN_M, JUMP_SPEED, FPS, jump_cuts


def _box(x, y, w=40, h=100):
    return [x, y - h, x + w, y]


class TestCameraPan(unittest.TestCase):
    def test_recheck_uses_full_window_span_without_relaxing_allowance(self):
        frames = list(range(0, 8)) + list(range(12, 20))
        feet = {}
        heights = {f: 100.0 for f in frames}
        scene = {}
        pan = 12.0
        x = 200.0
        for f in frames:
            if f > 0:
                x += pan
                scene[f] = np.array([pan, 0.0])
            feet[f] = (x, 500.0)
        original = jump_cuts(frames, feet, heights, scene)
        # A pure pan should not look like a player jump once motion is summed across the gap.
        cut = dict(frame=12, after=7, displacement_m=9.9, reason="jump")
        rec = recheck_jump_cut(cut, frames, feet, heights, scene)
        self.assertIsNotNone(rec)
        allow = JUMP_SPEED * ((12 - 7) / FPS) + JUMP_MARGIN_M
        self.assertAlmostEqual(rec["allow"], round(allow, 3))
        self.assertLessEqual(rec["dm_compensated"], rec["allow"])
        self.assertTrue(rec["pan_artifact"])
        self.assertEqual(original, [])

    def test_true_player_jump_is_not_marked_as_pan(self):
        frames = list(range(20))
        feet = {f: (100.0, 500.0) for f in frames}
        for f in range(10, 20):
            feet[f] = (700.0, 500.0)
        heights = {f: 100.0 for f in frames}
        scene = {f: np.array([0.0, 0.0]) for f in frames}
        cuts = jump_cuts(frames, feet, heights, scene)
        self.assertTrue(cuts)
        rec = recheck_jump_cut(cuts[0], frames, feet, heights, scene)
        self.assertIsNotNone(rec)
        self.assertFalse(rec["pan_artifact"])
        self.assertGreater(rec["dm_compensated"], rec["allow"])

    def test_pan_rejoin_draws_existing_name_on_bare_piece(self):
        pieces = [
            dict(tid=4, start=0, end=7, frames=list(range(0, 8))),
            dict(tid=4, start=12, end=19, frames=list(range(12, 20))),
        ]
        drawn = {(fi, 4): ("8", "piece_confirmed") for fi in range(0, 8)}
        conf = {(fi, 4): 0.9 for fi in list(range(0, 8)) + list(range(12, 20))}
        cache = dict(
            cuts=[dict(tid=4, cut=12, after=7, pan_artifact=True, other_cuts_between=[],
                       dm_original=9.9, dm_compensated=1.1, allow=3.5)],
            conf=conf,
        )
        out, log = rejoin_pan_cuts(pieces, drawn, cache)
        self.assertTrue(any(row.get("frames_named") for row in log), log)
        for fi in range(12, 20):
            self.assertEqual(out[(fi, 4)][0], "8")
            self.assertEqual(out[(fi, 4)][1], "pan_compensated_rejoin")
        for fi in range(0, 8):
            self.assertEqual(out[(fi, 4)][1], "piece_confirmed")

    def test_rejoin_respects_once_per_frame(self):
        pieces = [
            dict(tid=4, start=0, end=7, frames=list(range(0, 8))),
            dict(tid=4, start=12, end=19, frames=list(range(12, 20))),
        ]
        drawn = {(fi, 4): ("8", "piece_confirmed") for fi in range(0, 8)}
        for fi in range(12, 20):
            drawn[(fi, 9)] = ("8", "piece_confirmed")
        conf = {(fi, 4): 0.9 for fi in list(range(0, 8)) + list(range(12, 20))}
        cache = dict(
            cuts=[dict(tid=4, cut=12, after=7, pan_artifact=True, other_cuts_between=[],
                       dm_original=9.9, dm_compensated=1.1, allow=3.5)],
            conf=conf,
        )
        out, log = rejoin_pan_cuts(pieces, drawn, cache)
        for fi in range(12, 20):
            self.assertNotIn((fi, 4), out)
            self.assertEqual(out[(fi, 9)][0], "8")
        self.assertTrue(any(row.get("skipped_clash") for row in log))

    def test_number_cut_between_blocks_rejoin(self):
        pieces = [
            dict(tid=4, start=0, end=7, frames=list(range(0, 8))),
            dict(tid=4, start=12, end=19, frames=list(range(12, 20))),
        ]
        drawn = {(fi, 4): ("8", "piece_confirmed") for fi in range(0, 8)}
        cache = dict(
            cuts=[dict(tid=4, cut=12, after=7, pan_artifact=True, other_cuts_between=["number"],
                       dm_original=9.9, dm_compensated=1.1, allow=3.5)],
            conf={(fi, 4): 0.9 for fi in range(20)},
        )
        out, log = rejoin_pan_cuts(pieces, drawn, cache)
        for fi in range(12, 20):
            self.assertNotIn((fi, 4), out)
        self.assertTrue(any(row.get("skipped") for row in log))

    def test_apply_camera_pan_on_synthetic_tracks(self):
        frames = []
        pan = 10.0
        x = 180.0
        for fi in list(range(0, 8)) + list(range(12, 20)):
            if fi > 0:
                x += pan
            frames.append({
                "win_frame": fi,
                "tracks": [{"track_id": 4, "bbox": _box(x, 500), "conf": 0.92, "team": "A"}],
            })
        tracks = {"frames": frames}
        state = dict(
            pieces=[
                dict(tid=4, start=0, end=7, frames=list(range(0, 8))),
                dict(tid=4, start=12, end=19, frames=list(range(12, 20))),
            ],
            drawn={(fi, 4): ("8", "piece_confirmed") for fi in range(0, 8)},
            split_log=[dict(tid=4, cuts=[dict(frame=12, reason="jump", displacement_m=8.0, after=7)])],
        )
        cache = build_pan_cache(tracks, state["split_log"])
        self.assertTrue(cache["cuts"])
        result = apply_camera_pan(state, tracks)
        self.assertIn("pan_applied", result)


if __name__ == "__main__":
    unittest.main()
