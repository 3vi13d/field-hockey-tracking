import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import home_kit_hue as hk


def rows_for(home_ab, away_ab, n=40):
    rows = []
    for _ in range(n):
        rows.append([0, 1, 0, 0, 140, home_ab[0], home_ab[1], 0, 0, 0, 0, 0, 0])
        rows.append([0, 2, 1, 0, 220, away_ab[0], away_ab[1], 0, 0, 0, 0, 0, 0])
    return np.asarray(rows, float)


class HomeKitHueTest(unittest.TestCase):
    def setUp(self):
        self.model = hk.learn_shirt_chroma(rows_for((10, -7), (3, 5)))

    def test_sunlit_home_lower_shirt_restored(self):
        # bright, washed, but chroma still toward the learned home kit
        self.assertTrue(hk.should_restore("B", "B", (5, -13), (4, -3), (6, -8), self.model))

    def test_shadowed_home_lower_shirt_restored(self):
        self.assertTrue(hk.should_restore("B", "B", (6, -22), (3, -1), (-6, 8), self.model))

    def test_white_shirt_pink_socks_never_team_a(self):
        self.assertFalse(hk.should_restore("B", "B", (4, -20), (3, 4), (20, 6), self.model))
        self.assertTrue(hk.white_shirt_pink_socks((3, 4), (20, 6)))

    def test_away_shirt_stays_b(self):
        self.assertFalse(hk.should_restore("B", "B", (3, 6), (3, 5), (18, 4), self.model))

    def test_umpire_and_goalkeeper_stay(self):
        self.assertFalse(hk.should_restore("B", "umpire", (5, -20), (5, -12), (4, -8), self.model))
        self.assertFalse(hk.should_restore("B", "gk", (5, -20), (5, -12), (4, -8), self.model))

    def test_brightness_is_not_used(self):
        bright = rows_for((10, -7), (3, 5))
        dark = bright.copy()
        dark[:, 4] = 40
        a = hk.learn_shirt_chroma(bright)
        b = hk.learn_shirt_chroma(dark)
        np.testing.assert_allclose(a["axis"], b["axis"])

    def test_learned_axis_follows_the_game_kits(self):
        flipped = hk.learn_shirt_chroma(rows_for((3, 5), (10, -7)))
        self.assertTrue(hk.should_restore("B", "B", (2, 8), (3, 5), (4, 2), flipped))
        self.assertFalse(hk.should_restore("B", "B", (5, -13), (4, -3), (6, -8), flipped))

    def test_weak_home_lean_stays_b(self):
        self.assertFalse(hk.should_restore("B", "B", (5, -20), (4, -3), (6, -8), self.model, lower_share=0.10))


    def test_mixed_track_restores_only_home_stretch(self):
        # opposition stretch, then a clear home-kit stretch
        samples = [
            (10, np.array([3.0, 6.0])),
            (15, np.array([3.0, 5.0])),
            (20, np.array([4.0, -22.0])),
            (25, np.array([5.0, -24.0])),
            (30, np.array([6.0, -20.0])),
        ]
        kept = hk.home_stretches(samples, self.model)
        self.assertEqual(kept, [(20, 30)])
        self.assertFalse(hk.frame_in_stretches(10, kept, samples))
        self.assertTrue(hk.frame_in_stretches(25, kept, samples))


if __name__ == "__main__":
    unittest.main()

