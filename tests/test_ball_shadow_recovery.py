import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from ball_physics_filter import (
    accept_low_conf_candidates,
    apply_exclude_polygons,
    filter_ball_track,
)
from ball_roi_redetect import build_gap_targets


class TestBallShadowRecovery(unittest.TestCase):
    def test_exclude_polygon(self):
        poly = [[[50, 340], [170, 340], [170, 430], [50, 430]]]
        tr = {0: (100.0, 380.0, 0.9), 1: (500.0, 500.0, 0.9), 2: None}
        out, rem = apply_exclude_polygons(tr, poly)
        self.assertEqual(rem, [0])
        self.assertIsNone(out[0])
        self.assertEqual(out[1], (500.0, 500.0, 0.9))

    def test_trajectory_gated_low_conf(self):
        locked = {0: (100.0, 100.0, 0.8), 1: (110.0, 100.0, 0.8), 2: None, 3: (130.0, 100.0, 0.8), 4: None}
        cands = {
            2: [(121.0, 102.0, 0.14), (800.0, 800.0, 0.22)],  # near predicted (120,100) vs distant FP
            4: [(142.0, 101.0, 0.16)],  # 1-step forward extension
        }
        out, added = accept_low_conf_candidates(locked, cands, frames=[0, 1, 2, 3, 4], low_conf=0.12)
        self.assertEqual(added, [2, 4])
        self.assertAlmostEqual(out[2][0], 121.0)
        self.assertAlmostEqual(out[4][0], 142.0)

    def test_build_gap_targets(self):
        tr = {0: (100.0, 200.0, 0.9), 1: None, 2: None, 3: (130.0, 200.0, 0.9), 4: None}
        targets = build_gap_targets(tr, max_gap=10, max_speed=45.0)
        self.assertEqual(sorted(targets), [1, 2])
        self.assertAlmostEqual(targets[1][0], 110.0)
        self.assertAlmostEqual(targets[2][0], 120.0)

    def test_filter_ball_track_with_poly(self):
        poly = [[[50, 340], [170, 340], [170, 430], [50, 430]]]
        tr = {0: (100.0, 380.0, 0.9), 1: (500.0, 500.0, 0.9), 2: (505.0, 500.0, 0.9)}
        out, stats = filter_ball_track(tr, exclude_polygons=poly)
        self.assertEqual(stats['n_removed_poly'], 1)
        self.assertIsNone(out[0])
        self.assertIsNotNone(out[1])


if __name__ == '__main__':
    unittest.main()
