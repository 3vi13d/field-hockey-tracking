import json
import os
import subprocess
import sys
import tempfile
import unittest

SRC = os.path.join(os.path.dirname(__file__), '..', 'src')
sys.path.insert(0, SRC)

from ball_physics_filter import filter_ball_track, filter_speed_and_relock


def _track(n=60):
    return {f: None for f in range(n)}


def _moving_then_jump(k, step_xy, start=7):
    """Clean track on frames 0-5, then a jump far away starting at frame 7 with k detections."""
    t = _track()
    for i in range(6):
        t[i] = (500.0 + 10 * i, 500.0, 0.9)
    for j in range(k):
        t[start + j] = (950.0 + step_xy[0] * j, 600.0 + step_xy[1] * j, 0.5)
    return t


def _kept(out):
    return [f for f in sorted(out) if out[f] is not None]


class TestShortGapRestartGuard(unittest.TestCase):
    def test_stationary_fp_confirmed_by_two_or_three_detections_rejected(self):
        for k in (2, 3):
            t = _moving_then_jump(k, (0.0, 0.0))
            off, _ = filter_speed_and_relock(t, short_gap_guard=0)
            on, removed = filter_speed_and_relock(t)
            # Without the guard the confirmed stationary false positive is accepted (teleport).
            self.assertEqual(_kept(off), list(range(6)) + list(range(7, 7 + k)))
            # With the default 4-frame guard it is rejected and the old track is kept.
            self.assertEqual(_kept(on), list(range(6)))
            self.assertEqual(removed, list(range(7, 7 + k)))
            full, _ = filter_ball_track(t)
            self.assertEqual(_kept(full), list(range(6)))

    def test_genuine_restart_accepted_once_sustained_for_four_detections(self):
        short = _moving_then_jump(3, (-12.0, 3.0))
        out, _ = filter_speed_and_relock(short)
        self.assertEqual(_kept(out), list(range(6)))

        sustained = _moving_then_jump(6, (-12.0, 3.0))
        out, _ = filter_speed_and_relock(sustained)
        # The first detections inside the 4-frame window are held back, then the
        # sustained new path re-locks once it is more than 4 frames after the old track.
        self.assertEqual(_kept(out), list(range(6)) + [10, 11, 12])
        full, _ = filter_ball_track(sustained)
        self.assertEqual(_kept(full), list(range(6)) + [10, 11, 12])

    def test_restart_after_long_gap_unaffected(self):
        # A confirmed restart well after the guard window keeps the existing distant re-lock behaviour.
        t = _moving_then_jump(3, (6.0, 7.0), start=16)
        off, _ = filter_speed_and_relock(t, short_gap_guard=0)
        on, _ = filter_speed_and_relock(t)
        self.assertEqual(_kept(on), _kept(off))
        self.assertEqual(_kept(on), list(range(6)) + [16, 17, 18])

    def test_continuous_fast_play_unaffected(self):
        t = _track(40)
        for i in range(40):
            t[i] = (100.0 + 45 * i, 300.0 + 20 * i, 0.8)  # about 49 px/frame, fast but physical
        off, _ = filter_speed_and_relock(t, short_gap_guard=0)
        on, removed = filter_speed_and_relock(t)
        self.assertEqual(removed, [])
        self.assertEqual(on, off)
        self.assertEqual(_kept(on), list(range(40)))

    def test_guard_disabled_matches_previous_behaviour(self):
        cases = [_moving_then_jump(k, (0.0, 0.0)) for k in (2, 3, 4)]
        cases += [_moving_then_jump(k, (-12.0, 3.0)) for k in (2, 3, 4, 6)]
        for t in cases:
            default_off, rem_default_off = filter_speed_and_relock(t, short_gap_guard=0)
            # Reference: a jump confirmed by follow-up detections restarts the track.
            self.assertTrue(any(default_off[f] is not None for f in t if f >= 7))
            full_off, _ = filter_ball_track(t, short_gap_guard=0)
            self.assertEqual(_kept(full_off), _kept(default_off))

    def test_cli_flag_default_and_disable(self):
        t = _moving_then_jump(3, (0.0, 0.0))
        frames = [dict(frame=f, ball=(list(v[:2]) if v else None), conf=(v[2] if v else 0.0))
                  for f, v in sorted(t.items())]
        with tempfile.TemporaryDirectory() as d:
            inp = os.path.join(d, 'in.json')
            with open(inp, 'w') as fh:
                json.dump(dict(frames=frames), fh)
            script = os.path.join(SRC, 'ball_physics_filter.py')
            results = {}
            for name, extra in (('default', []), ('off', ['--short_gap_guard', '0'])):
                out = os.path.join(d, name + '.json')
                subprocess.run([sys.executable, script, '--inp', inp, '--out', out] + extra,
                               check=True, capture_output=True)
                with open(out) as fh:
                    results[name] = [r['frame'] for r in json.load(fh)['frames'] if r['ball']]
        self.assertEqual(results['default'], list(range(6)))
        self.assertEqual(results['off'], list(range(6)) + [7, 8, 9])


if __name__ == '__main__':
    unittest.main()
