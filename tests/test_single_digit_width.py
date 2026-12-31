import os
import sys
import unittest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from single_digit_width import choose, choose_fallback, choose_piece, geom_ok, height_ok


def row(frame, digit, cf, width_ratio, aspect=0.75, rel_cx=0.45, box_w=32, box_h=100):
    return {
        "frame": frame,
        "digit": str(digit),
        "cf": cf,
        "geom": {
            "width_ratio": width_ratio,
            "aspect": aspect,
            "rel_cx": rel_cx,
            "box_w": box_w,
            "box_h": box_h,
        },
    }


class SingleDigitWidthTests(unittest.TestCase):
    def test_narrow_box_four_fails_box_width_but_passes_height(self):
        g = row(10, "4", 0.97, 0.31, box_w=32, box_h=100)["geom"]
        self.assertFalse(geom_ok(g))
        self.assertTrue(height_ok(g))

    def test_fallback_accepts_spread_narrow_box_fours(self):
        rows = [
            row(1566, "4", 0.971, 0.312),
            row(1589, "4", 0.959, 0.314),
            row(1590, "4", 0.965, 0.268),
        ]
        self.assertIsNone(choose(rows))
        self.assertEqual(choose_fallback(rows), "4")
        self.assertEqual(choose_piece(rows), "4")

    def test_existing_clustered_width_pass_is_kept(self):
        rows = [
            row(1967, "2", 0.991, 0.155, box_w=40, box_h=100),
            row(1968, "2", 0.972, 0.145, box_w=40, box_h=100),
            # later narrow-box reads of the same digit must not widen the original span
            row(1990, "2", 0.980, 0.28, box_w=32, box_h=100),
            row(2010, "2", 0.970, 0.27, box_w=32, box_h=100),
        ]
        self.assertEqual(choose(rows), "2")
        self.assertEqual(choose_piece(rows), "2")

    def test_existing_names_stay_when_later_reads_would_spread(self):
        rows = [
            row(7524, "3", 0.983, 0.200, box_w=40, box_h=100),
            row(7525, "3", 0.991, 0.196, box_w=40, box_h=100),
            row(7560, "3", 0.995, 0.258, box_w=36, box_h=100),
            row(7564, "3", 0.968, 0.228, box_w=36, box_h=100),
        ]
        self.assertEqual(choose(rows), "3")
        self.assertEqual(choose_piece(rows), "3")

    def test_clustered_fallback_does_not_name_unreadable_piece(self):
        # clustered height-passing reads, like a piece whose number is not confirmed
        rows = [
            row(5923, "3", 0.955, 0.271),
            row(5926, "3", 0.974, 0.248),
            row(5928, "3", 0.986, 0.239),
            row(5931, "3", 0.990, 0.246),
        ]
        self.assertIsNone(choose(rows))
        self.assertIsNone(choose_fallback(rows))

    def test_fallback_does_not_assign_nine(self):
        rows = [
            row(10, "9", 0.98, 0.30),
            row(30, "9", 0.97, 0.29),
            row(40, "9", 0.99, 0.28),
        ]
        self.assertIsNone(choose(rows))
        self.assertIsNone(choose_fallback(rows))

    def test_fallback_rejects_two_digit_conflict(self):
        rows = [
            row(10, "3", 0.98, 0.30),
            row(30, "3", 0.97, 0.29),
            row(40, "3", 0.99, 0.28),
        ]
        self.assertIsNone(choose_fallback(rows, track_reads=[("13", 0.90)]))
        self.assertEqual(choose_fallback(rows, track_reads=[("3", 0.90)]), "3")

    def test_spacing_rejection_with_two_current_strong_reads_is_not_reopened(self):
        rows = [
            row(100, "6", 0.99, 0.20, box_w=40, box_h=100),
            row(120, "6", 0.98, 0.21, box_w=40, box_h=100),
            row(140, "6", 0.97, 0.28, box_w=34, box_h=100),
            row(160, "6", 0.96, 0.27, box_w=34, box_h=100),
        ]
        self.assertIsNone(choose(rows))
        self.assertIsNone(choose_fallback(rows))

    def test_partial_fourteen_is_not_accepted_as_one(self):
        rows = [
            row(12600, "1", 0.969, 0.261, aspect=0.796, rel_cx=0.285, box_w=37, box_h=100),
            row(12589, "1", 0.908, 0.100, aspect=0.682, rel_cx=0.551, box_w=34, box_h=100),
        ]
        self.assertIsNone(choose(rows))
        self.assertIsNone(choose_fallback(rows))


if __name__ == "__main__":
    unittest.main()
