import os
import sys
import unittest
from collections import Counter

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from split_tracks import (
    APP_KIT_MID,
    APP_W,
    CLEAN,
    GAP_CAP,
    apply_cuts,
    appearance_cuts,
    enforce_once_per_frame,
    gap_cuts,
    jump_cuts,
    name_piece,
    number_cuts,
    separate_moments,
    split_and_name,
)


def _box(x, y, w=40, h=80):
    return [x, y, x + w, y + h]


class TestSplitTracks(unittest.TestCase):
    def test_thresholds_match_promoted_split(self):
        self.assertEqual(GAP_CAP, 45)
        self.assertEqual(APP_W, 15)
        self.assertEqual(APP_KIT_MID, 0.28)
        self.assertEqual(CLEAN, 0.80)

    def test_colour_split_uses_kit_score_crossing(self):
        samples = [(i * 3, 0.0) for i in range(20)] + [(60 + i * 3, 0.85) for i in range(20)]
        cuts = appearance_cuts(samples)
        self.assertEqual(len(cuts), 1, cuts)
        self.assertEqual(cuts[0]["reason"], "appearance")

    def test_colour_split_ignores_small_change_that_does_not_cross(self):
        samples = [(i * 3, 0.40) for i in range(20)] + [(60 + i * 3, 0.70) for i in range(20)]
        self.assertEqual(appearance_cuts(samples), [])

    def test_colour_split_needs_crossing_of_0_28(self):
        samples = [(i * 3, -0.40) for i in range(20)] + [(60 + i * 3, 0.20) for i in range(20)]
        self.assertEqual(appearance_cuts(samples), [])

    def test_colour_split_needs_diff_of_0_50(self):
        samples = [(i * 3, 0.10) for i in range(20)] + [(60 + i * 3, 0.45) for i in range(20)]
        self.assertEqual(appearance_cuts(samples), [])

    def test_separate_moments_uses_span_not_neighbours(self):
        self.assertTrue(separate_moments(list(range(671, 699))))
        self.assertFalse(separate_moments([1524, 1525, 1526]))
        self.assertFalse(separate_moments([100]))
        self.assertTrue(separate_moments([100, 115]))
        self.assertFalse(separate_moments([100, 114]))

    def test_gap_cut_splits_long_missing_run(self):
        frames = list(range(100, 160)) + list(range(220, 280))
        cuts = gap_cuts(frames)
        self.assertTrue(any(c["frame"] == 220 and c["gap"] == 61 for c in cuts), cuts)
        pieces = apply_cuts(frames, cuts)
        spans = [(p[0], p[-1]) for p in pieces]
        self.assertEqual(spans, [(100, 159), (220, 279)])

    def test_name_needs_two_separate_moments(self):
        self.assertIsNone(name_piece(Counter({"21": 3.0}), {"21": [1524, 1525, 1526]}))
        self.assertEqual(name_piece(Counter({"21": 20.0}), {"21": list(range(671, 699))}), "21")

    def test_number_cut_needs_repeated_separate_reads(self):
        reads = [(10, "4"), (30, "4"), (80, "21"), (100, "21")]
        cuts = number_cuts(reads)
        self.assertEqual(len(cuts), 1)
        self.assertEqual(cuts[0]["before"], "4")
        self.assertEqual(cuts[0]["after_num"], "21")
        reads = [(10, "4"), (11, "4"), (80, "21"), (81, "21")]
        self.assertEqual(number_cuts(reads), [])

    def test_jump_cut_fires_on_uncompensated_teleport(self):
        frames = list(range(20))
        feet = {f: (100.0 + f, 400.0) for f in frames}
        for f in range(10, 20):
            feet[f] = (800.0 + f, 400.0)
        heights = {f: 80.0 for f in frames}
        scene = {f: (0.0, 0.0) for f in frames}
        cuts = jump_cuts(frames, feet, heights, scene)
        self.assertTrue(cuts)
        self.assertEqual(cuts[0]["reason"], "jump")

    def test_once_per_frame_drops_weaker_duplicate(self):
        drawn = {(10, 1): ("7", "piece_confirmed"), (10, 2): ("7", "piece_confirmed")}
        piece_of = {(1, 10): 0, (2, 10): 1}
        clean_support = {0: {"7": 8}, 1: {"7": 2}}
        conf_at = {(10, 1): 0.9, (10, 2): 0.8}
        drops, before, after = enforce_once_per_frame(drawn, piece_of, clean_support, conf_at)
        self.assertEqual(before, 1)
        self.assertEqual(after, 0)
        self.assertEqual(drops, 1)
        self.assertIn((10, 1), drawn)
        self.assertNotIn((10, 2), drawn)

    def test_split_and_name_on_synthetic_tracks(self):
        frames = []
        reads = {}
        for fi in range(40):
            frames.append({
                "win_frame": fi,
                "tracks": [
                    {"track_id": 1, "bbox": _box(100, 200), "conf": 0.9, "team": "A"},
                    {"track_id": 2, "bbox": _box(400, 220), "conf": 0.9, "team": "A"},
                ],
            })
            reads[f"{fi}:1"] = {"reads": [["11", 0.92]]}
            reads[f"{fi}:2"] = {"reads": [["14", 0.91]]}
        tracks = {"frames": frames}
        roster = {"players": {"11": "player_01", "14": "player_02"}}
        result = split_and_name(tracks, reads, roster=roster, team="A")
        self.assertEqual(result["dups_after"], 0)
        named = [label for label in result["drawn"].values()]
        self.assertTrue(named)
        nums_on_frame_20 = [result["drawn"][k][0] for k in result["drawn"] if k[0] == 20]
        self.assertEqual(sorted(nums_on_frame_20), ["11", "14"])
        self.assertEqual(len(nums_on_frame_20), len(set(nums_on_frame_20)))


if __name__ == "__main__":
    unittest.main()
