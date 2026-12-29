import os
import sys
import unittest
from collections import Counter

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from asymmetric_kit_assignment import decide, is_official, residual_threshold, Kits
from cached_kit_lookup import apply_lookup
from kit_legs import extract_legs, robust_socks


class TestAsymmetricKitLookup(unittest.TestCase):
    def test_asymmetric_team_changes(self):
        frames = np.arange(5) * 5
        a = np.full((5, 2), 0.6)
        b = np.full((5, 2), -0.6)
        self.assertEqual(decide("B", a, frames, Counter({"A": 5})), "A")
        self.assertEqual(decide("B", a, frames, Counter({"B": 5})), "B")
        mixed = a.copy()
        mixed[:, 1] = -0.2
        self.assertEqual(decide("B", mixed, frames, Counter()), "B")
        self.assertEqual(decide("A", b, frames, Counter()), "B")

    def test_official_distance(self):
        w = np.array([[[80., 0., -20.], [80., 0., -20.], [80., 0., -20.]],
                      [[220., 0., 0.], [220., 0., 0.], [220., 0., 0.]]])
        k = Kits([w], np.ones((3, 3)), 30)
        middle = (w[0] + w[1]) / 2
        other = middle.copy()
        other[:, 1] += 60
        r = k.residuals(np.array([middle, other]), np.array([0, 0]))
        self.assertAlmostEqual(float(r[0]), 0.)
        self.assertGreater(float(r[1]), 0.)
        threshold = residual_threshold([1., 1.1, .9, 1., 1.])
        self.assertTrue(is_official(np.repeat(r[1], 3), threshold))
        self.assertFalse(is_official(np.repeat(r[0], 3), threshold))

    def test_one_different_leg_region(self):
        img = np.full((100, 40, 3), (150, 40, 20), np.uint8)
        img[78:90, 6:20] = (255, 255, 255)
        legs = extract_legs(img, [0, 0, 40, 100])
        robust = robust_socks(np.array([legs], float), np.ones(3))
        expected = cv2.cvtColor(np.array([[[150, 40, 20]]], np.uint8), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
        expected[1:] -= 128
        np.testing.assert_allclose(robust[0], expected)

    def test_lookup_applies_and_rejects_stale_input(self):
        before = {"track_id": 1, "team": "A", "roster_confirmed": True}
        after = {"track_id": 1, "team": "umpire", "roster_confirmed": False}
        D = {"drawn": {(0, 1): ("2", "piece_confirmed")}}
        T = {"frames": [{"win_frame": 0, "tracks": [dict(before)]}]}
        L = {"drawn": [((0, 1), ("2", "piece_confirmed"), None)],
             "tracks": {(0, 1): (before, after)}}
        out, tracks = apply_lookup(D, T, L)
        self.assertIsNone(out["drawn"][0, 1])
        self.assertEqual(tracks["frames"][0]["tracks"][0], after)
        with self.assertRaises(ValueError):
            apply_lookup(D, T, L)


if __name__ == "__main__":
    unittest.main()
