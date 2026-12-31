import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import ball_plausibility as bp


class BallPlausibilityTest(unittest.TestCase):
    def test_prefers_the_ball_near_players_over_a_spare_ball(self):
        n = 400
        H, V = np.tile(np.diag([0.05, 0.05, 1.0]), (n, 1, 1)), np.ones(n, bool)
        spare = [100.0, 100.0]
        real = lambda i: [800.0 + i, 600.0]
        ball = dict(fps=30.0, frames=[dict(frame=i, ball=list(spare), conf=0.5) for i in range(n)])
        low = [dict(frame=i, cands=[spare + [0.5], real(i) + [0.4]]) for i in range(n)]
        tracks = dict(frames=[dict(win_frame=i, tracks=[dict(track_id=1, conf=0.9, team='A',
                      bbox=[real(i)[0] - 10, 560, real(i)[0] + 10, 610])]) for i in range(n)])
        out = bp.smooth(ball, low, tracks, H, V)
        self.assertTrue(out['ball_plausibility']['distractors'])
        self.assertEqual(out['frames'][200]['ball'], real(200))

    def test_drops_an_unattended_still_ball(self):
        n = 60
        H, V = np.tile(np.diag([0.05, 0.05, 1.0]), (n, 1, 1)), np.ones(n, bool)
        ball = dict(fps=30.0, frames=[dict(frame=i, ball=[400.0, 400.0], conf=0.6) for i in range(n)])
        tracks = dict(frames=[dict(win_frame=i, tracks=[dict(track_id=1, conf=0.9, team='A',
                      bbox=[470, 360, 490, 400])]) for i in range(n)])
        out = bp.smooth(ball, None, tracks, H, V)
        self.assertIsNone(out['frames'][30]['ball'])

    def test_no_candidates_draws_nothing(self):
        n = 50
        H, V = np.tile(np.diag([0.05, 0.05, 1.0]), (n, 1, 1)), np.ones(n, bool)
        ball = dict(fps=30.0, frames=[dict(frame=i, ball=None, conf=0.0) for i in range(n)])
        out = bp.smooth(ball, [dict(frame=i, cands=[]) for i in range(n)], dict(frames=[]), H, V)
        self.assertTrue(all(f['ball'] is None for f in out['frames']))


if __name__ == "__main__":
    unittest.main()
