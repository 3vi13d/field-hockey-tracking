import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import rules_layer as rl
import umpire_kit as uk
from asymmetric_kit_assignment import bbox_key


class RulesUmpireTest(unittest.TestCase):
    def test_median_matches_numpy(self):
        rng = np.random.default_rng(0)
        for n in range(1, 40):
            a = rng.normal(size=(n, 3))
            self.assertEqual(rl._median0(a).tobytes(), np.median(a, 0).tobytes())

    def test_adaptive_lookup_matches_full_parse(self):
        frames = [dict(win_frame=i, tracks=[dict(bbox=[i, 0, 10, 20]), dict(bbox=[i + 5.04, 1, 9, 9]),
                                            dict(bbox=[i, 0, 10, 20])]) for i in range(20)]
        teams = [["A", "B", "gk"] for _ in frames]
        for indent in (None, 1):
            with tempfile.TemporaryDirectory() as root:
                os.mkdir(os.path.join(root, "_pipeline"))
                with open(os.path.join(root, "_pipeline/tracks_pitch_filtered.json"), "w") as f:
                    json.dump(dict(version=1, frames=frames), f, indent=indent)
                with open(os.path.join(root, "_pipeline/teams_raw_v2.json"), "w") as f:
                    json.dump(dict(teams=teams), f)
                ad = uk.Adaptive(root)
                self.assertEqual(ad.get((3, bbox_key([3, 0, 10, 20]))), "gk")
                self.assertEqual(ad.get((3, uk._key([8.04, 1, 9, 9]))), "B")
                self.assertIsNone(ad.get((3, bbox_key([3, 0, 11, 20]))))
                self.assertIsNone(ad.get((99, bbox_key([0, 0, 1, 1]))))
                self.assertEqual(ad.text is not None, indent is None)


if __name__ == "__main__":
    unittest.main()
