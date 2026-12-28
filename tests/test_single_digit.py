import os
import sys
import unittest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from single_digit import (
    apply_single_digit,
    build_signal_cache,
    choose_single_digit,
    clean,
    confirm_single_digits,
    partial_digit_conflict,
)
from split_tracks import split_and_name


def _box(x, y, w=40, h=90):
    return [x, y, x + w, y + h]


class TestSingleDigitGuard(unittest.TestCase):
    def test_partial_read_14_as_4_is_rejected(self):
        reads = [(10, "4", 0.91), (20, "4", 0.90), (30, "14", 0.70)]
        self.assertTrue(partial_digit_conflict("4", reads, roster={"4", "14"}))
        self.assertIsNone(choose_single_digit(reads, roster={"4", "14"}))

    def test_lone_digit_without_two_digit_read_can_confirm_when_roster_lists_it(self):
        reads = [(10, "4", 0.91), (25, "4", 0.88), (40, "4", 0.93)]
        self.assertFalse(partial_digit_conflict("4", reads, roster={"4", "9"}))
        self.assertEqual(choose_single_digit(reads, roster={"4", "9"}), "4")

    def test_roster_two_digit_blocks_unconfirmed_partial(self):
        reads = [(10, "4", 0.95), (20, "4", 0.94), (30, "4", 0.96)]
        self.assertTrue(partial_digit_conflict("4", reads, roster={"14"}))
        self.assertIsNone(choose_single_digit(reads, roster={"14"}))

    def test_clean_requires_confidence_and_kit(self):
        ok, reasons = clean(dict(
            team_frac=1.0, conf_med=0.80, kit_med=0.20, frac_white=0.01,
            n_other=1, internal_cuts=[],
        ))
        self.assertTrue(ok, reasons)
        ok, reasons = clean(dict(
            team_frac=1.0, conf_med=0.40, kit_med=0.20, frac_white=0.01,
            n_other=1, internal_cuts=[],
        ))
        self.assertFalse(ok)
        self.assertTrue(any("confidence" in r for r in reasons))

    def test_cache_and_apply_skip_partial_and_enforce_once_per_frame(self):
        frames = []
        reads = {}
        kit = {}
        for fi in range(30):
            frames.append({
                "win_frame": fi,
                "tracks": [
                    {"track_id": 1, "bbox": _box(200, 300), "conf": 0.85, "team": "A"},
                    {"track_id": 2, "bbox": _box(500, 310), "conf": 0.86, "team": "A"},
                ],
            })
            reads[(1, fi)] = [("4", 0.92)]
            reads[(2, fi)] = [("4", 0.91)]
            kit[f"{fi}:1"] = [0.05, 0.20]
            kit[f"{fi}:2"] = [0.05, 0.20]
        tracks = {"frames": frames}
        split = split_and_name(tracks, reads, kit=kit, roster={"4": "player_01"}, team="A")
        self.assertTrue(all(v is None for v in split["names"].values()))
        cache = build_signal_cache(split["pieces"], split["names"], tracks, reads, kit=kit,
                                   split_log=split["split_log"], team="A")
        self.assertTrue(cache)
        drawn, names, named, rejected = apply_single_digit(
            split["drawn"], split["pieces"], dict(split["names"]), cache, roster={"4": "player_01"},
        )
        on_frame = {}
        for (fi, tid), val in drawn.items():
            on_frame.setdefault(fi, []).append(val[0])
        for fi, nums in on_frame.items():
            self.assertEqual(len(nums), len(set(nums)), (fi, nums))
        self.assertTrue(named or rejected)

    def test_confirm_rejects_piece_with_14_and_4(self):
        frames = []
        reads = {}
        kit = {}
        for fi in range(24):
            frames.append({
                "win_frame": fi,
                "tracks": [{"track_id": 7, "bbox": _box(180, 260), "conf": 0.88, "team": "A"}],
            })
            reads[(7, fi)] = [("4", 0.93)] if fi % 3 else [("14", 0.72), ("4", 0.90)]
            kit[f"{fi}:7"] = [0.04, 0.22]
        tracks = {"frames": frames}
        split = split_and_name(tracks, reads, kit=kit, roster={"4": "player_01", "14": "player_02"})
        result = confirm_single_digits(split, tracks, reads, kit=kit, roster={"4": "player_01", "14": "player_02"})
        drawn_nums = {v[0] for v in result["drawn"].values()}
        self.assertNotIn("4", drawn_nums)


if __name__ == "__main__":
    unittest.main()
