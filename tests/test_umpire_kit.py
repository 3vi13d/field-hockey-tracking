import os
import sys
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from asymmetric_kit_assignment import Kits
import umpire_kit as uk


def lab(rgb):
    px = np.array([[rgb[::-1]]], np.uint8)
    v = cv2.cvtColor(px, cv2.COLOR_BGR2Lab)[0, 0].astype(float)
    v[1:] -= 128
    return v


HOME, AWAY, OFFICIAL = lab([30, 70, 190]), lab([235, 235, 235]), lab([200, 30, 40])


class Scene:
    def __init__(self):
        self.frames, self.X, self.fi, self.tid = {}, [], [], []

    def add(self, tid, f, shirt, team="B", x=0, **extra):
        t = dict(track_id=tid, team=team, conf=0.8, bbox=[x, 0, x + 20, 60], **extra)
        self.frames.setdefault(f, []).append(t)
        self.X.append(np.repeat(np.asarray(shirt, float)[None], 3, axis=0))
        self.fi.append(f)
        self.tid.append(tid)
        return t

    def build(self):
        X = np.asarray(self.X, float)
        fi, tid = np.asarray(self.fi), np.asarray(self.tid)
        kits = Kits([np.array([np.repeat(HOME[None], 3, 0), np.repeat(AWAY[None], 3, 0)])], np.ones((3, 3)), 30)
        data = SimpleNamespace(X=X, fi=fi, tid=tid, row={(int(f), int(t)): i for i, (f, t) in enumerate(zip(fi, tid))},
                               kits=kits, adaptive={}, profiles={}, gk_names=set(),
                               clean=X[:, 0].copy(), clean_guess=np.zeros(len(X), bool))
        return data, {"frames": [dict(win_frame=f, tracks=self.frames[f]) for f in sorted(self.frames)]}


def learned(data):
    u = uk.Umpires.__new__(uk.Umpires)
    u.data, u.center, u.radius, u.limit, u.report, u.video = data, OFFICIAL, 15.0, 2, {}, None
    return u


def teams(T):
    return {(f["win_frame"], t["track_id"]): t["team"] for f in T["frames"] for t in f["tracks"]}


def at(T, f):
    return next(fr["tracks"] for fr in T["frames"] if fr["win_frame"] == f)


class TestUmpireKit(unittest.TestCase):
    def test_kit_is_learned_without_prior(self):
        for rgb in ([240, 220, 20], [200, 30, 40], [30, 30, 30]):
            official = lab(rgb)
            s = Scene()
            for p in range(12):
                for k in range(20):
                    if p < 8:
                        s.add(p, k, HOME if p % 2 == 0 else AWAY, "A" if p % 2 == 0 else "B", x=p * 30)
                    else:
                        s.add(p, k + (p - 2) * 20, official)
            data, T = s.build()
            u = uk.Umpires(data, T, "unused.mp4", {})
            np.testing.assert_allclose(u.center, official)
            self.assertIsNone(u.report["colour_prior"])
            self.assertTrue(u.match(data.X[data.tid == 8], data.fi[data.tid == 8]))
            self.assertFalse(u.match(data.X[data.tid == 0], data.fi[data.tid == 0]))

    def test_at_most_two_umpires_and_names_cleared(self):
        s = Scene()
        for p in range(3):
            for f in range(10 - p):
                s.add(p, f, OFFICIAL, x=p * 30)
        data, T = s.build()
        D, T, rep = uk.apply_umpires(data, learned(data), T, {"drawn": {(0, 0): ("7", "x")}})
        self.assertEqual(rep["cap_rejected_tracks"], [2])
        self.assertEqual(rep["max_umpires_per_frame"], 2)
        self.assertIsNone(D["drawn"][(0, 0)])
        self.assertEqual(teams(T)[(0, 2)], "B")

    def test_goalkeeper_is_left_alone(self):
        s = Scene()
        for f in range(10):
            s.add(1, f, OFFICIAL, rules_from="gk")
        data, T = s.build()
        _, T, rep = uk.apply_umpires(data, learned(data), T, {"drawn": {}})
        self.assertEqual(rep["changes"], [])

    def handover(self, shirt, **extra):
        s = Scene()
        for f in range(10):
            s.add(1, f, OFFICIAL)
        s.add(2, 10, shirt, "A", **extra)
        s.add(2, 11, shirt, "A")
        return s

    def test_carry_joins_matching_detections(self):
        data, T = self.handover(OFFICIAL).build()
        _, T, rep = uk.apply_umpires(data, learned(data), T, {"drawn": {}})
        self.assertEqual([m["tid"] for m in rep["handovers"]], [2])
        self.assertEqual(at(T, 10)[0]["team"], "umpire")

    def test_carry_skips_players_and_empty_samples(self):
        data, T = self.handover(HOME).build()
        _, T, rep = uk.apply_umpires(data, learned(data), T, {"drawn": {}})
        self.assertEqual(rep["handovers"], [])
        data, T = self.handover(OFFICIAL).build()
        data.clean[data.tid == 2] = np.nan
        _, T, rep = uk.apply_umpires(data, learned(data), T, {"drawn": {}})
        self.assertEqual(rep["handovers"], [])
        self.assertEqual(at(T, 10)[0]["team"], "A")

    def test_carry_never_takes_interpolated_frames(self):
        data, T = self.handover(OFFICIAL, interpolated=True).build()
        _, T, rep = uk.apply_umpires(data, learned(data), T, {"drawn": {}})
        self.assertEqual(rep["handovers"], [])
        s = self.handover(OFFICIAL)
        s.add(2, 12, OFFICIAL, "A", interpolated=True)
        data, T = s.build()
        _, T, rep = uk.apply_umpires(data, learned(data), T, {"drawn": {}})
        self.assertEqual(at(T, 11)[0]["team"], "umpire")
        self.assertEqual(at(T, 12)[0]["team"], "A")

    def test_carry_leaves_named_pieces(self):
        data, T = self.handover(OFFICIAL).build()
        _, T, rep = uk.apply_umpires(data, learned(data), T, {"drawn": {(11, 2): ("9", "x")}})
        self.assertEqual(rep["handovers"], [])

    def test_switched_end_is_hidden(self):
        s = Scene()
        for f in range(40):
            s.add(1, f, OFFICIAL if f < 35 else HOME)
        data, T = s.build()
        _, T, rep = uk.apply_umpires(data, learned(data), T, {"drawn": {}})
        self.assertEqual(rep["changes"][0]["hidden_edge"], 5)
        self.assertEqual(at(T, 39)[0]["conf"], 0.0)


if __name__ == "__main__":
    unittest.main()
