import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import ball_round_trip as brt


def homography(n):
    # 20 px per yard
    return np.tile(np.diag([0.05, 0.05, 1.0]), (n, 1, 1)), np.ones(n, bool)


def ball(pos):
    return dict(fps=30.0, frames=[dict(frame=i, ball=None if p is None else [p[0] * 20, p[1] * 20], conf=0.4)
                                  for i, p in enumerate(pos)])


def players(n, at):
    return dict(frames=[dict(win_frame=i, tracks=[dict(track_id=k, conf=0.9, team='A',
                                                       bbox=[x * 20 - 5, y * 20 - 40, x * 20 + 5, y * 20])
                                                  for k, (x, y) in enumerate(at)]) for i in range(n)])


def excursion():
    return [(30, 30)] * 20 + [None] * 10 + [(30, 10)] * 10 + [None] * 8 + [(30, 30)] * 20


class BallRoundTripTest(unittest.TestCase):
    def test_teleport_is_found_and_filled(self):
        b = ball(excursion())
        H, V = homography(len(b['frames']))
        self.assertEqual(len(brt.find_round_trips(b['frames'], H, V, 30.0)), 1)
        out = brt.fix_round_trips(b, players(len(b['frames']), [(30.5, 30)]), H, V)
        self.assertEqual(out['round_trip_filter']['removed'], 1)
        self.assertEqual(brt.find_round_trips(out['frames'], H, V, 30.0), [])
        self.assertEqual(out['frames'][35]['ball'], [600.0, 600.0])
        self.assertEqual(b['frames'][35]['ball'], [600, 200])

    def test_kept_when_players_are_at_the_excursion(self):
        b = ball(excursion())
        H, V = homography(len(b['frames']))
        out = brt.fix_round_trips(b, players(len(b['frames']), [(30, 10.5)]), H, V)
        self.assertEqual(out['round_trip_filter']['removed'], 0)
        self.assertEqual(out['frames'], b['frames'])

    def test_long_pass_is_untouched(self):
        pos = [(10 + i * 0.6, 25) if i % 7 else None for i in range(90)]
        b = ball(pos)
        H, V = homography(len(pos))
        out = brt.fix_round_trips(b, players(len(pos), [(10, 25)]), H, V)
        self.assertEqual(out['frames'], b['frames'])

    def test_slow_return_is_not_a_round_trip(self):
        pos = [(30, 30)] * 10 + [None] * 50 + [(30, 20)] * 10 + [None] * 50 + [(30, 30)] * 10
        H, V = homography(len(pos))
        self.assertEqual(brt.find_round_trips(ball(pos)['frames'], H, V, 30.0), [])

    def test_without_homography(self):
        b = ball(excursion())
        self.assertEqual(len(brt.find_round_trips(b['frames'], fps=30.0, width=1200)), 1)


if __name__ == "__main__":
    unittest.main()
