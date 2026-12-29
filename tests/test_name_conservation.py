import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import name_conservation as nc


def model():
    part = dict(mu=[0, 0, 0], sd=[1, 1, 1], centres=[[100, 0, 0], [0, 0, 0]], team=["A", "B"])
    return dict(shirt=part, sock=part)


def scene(spans, named, overlap=(), reads=None):
    """spans: tid -> (start, end, x, hair). Each track is one piece."""
    n = max(s[1] for s in spans.values()) + 60
    frames = [dict(win_frame=i, tracks=[]) for i in range(n)]
    pieces, piece_of, pitch, bands, hair = [], {}, [], [], []
    for p, (tid, (a, b, x, h)) in enumerate(spans.items()):
        fs = list(range(a, b + 1))
        pieces.append(dict(tid=tid, start=a, end=b, frames=fs))
        for f in fs:
            piece_of[(tid, f)] = p
            frames[f]["tracks"].append(dict(track_id=tid, team="A", conf=0.9, bbox=[x * 10, 100, x * 10 + 40, 220]))
            pitch.append([f, tid, x, 10.0, 1, 0, 0])
            bands.append([f, tid, 0, 0] + [100, h / 10, 0] * 3)
            if f % 3 == 0:
                hair.append([f, tid, h, h / 20, h / 10, h / 1000, h / 500, h])
    drawn = {}
    for tid, (num, src) in named.items():
        a, b = spans[tid][:2]
        for f in range(a, b + 1):
            drawn[(f, tid)] = (num, src)
    inputs = dict(pitch=np.array(pitch, float), bands=np.array(bands, float), cluster_model=model(),
                  overlap=np.array(overlap, int).reshape(-1, 2), reads=reads or {}, roster={"3", "7", "9"},
                  hair=np.array(hair, float), keepers=())
    return dict(drawn=drawn), dict(pieces=pieces, piece_of=piece_of, split_log=[]), dict(frames=frames), inputs


class NameConservationTest(unittest.TestCase):
    def crossing(self, reads=None):
        spans = {1: (0, 99, 10, 120), 2: (0, 99, 11, 60), 3: (105, 200, 11, 121), 4: (105, 200, 10, 59),
                 5: (300, 400, 50, 110), 6: (300, 400, 70, 70)}
        named = {1: ("7", "piece_confirmed"), 2: ("3", "piece_confirmed"),
                 5: ("7", "piece_confirmed"), 6: ("3", "piece_confirmed")}
        return scene(spans, named, reads=reads)

    def test_crossing_is_resolved_by_appearance(self):
        D, B, T, I = self.crossing()
        out, _ = nc.conserve(D, B, {}, T, I)
        self.assertEqual(out["drawn"][(150, 3)], ("7", nc.SOURCE))
        self.assertEqual(out["drawn"][(150, 4)], ("3", nc.SOURCE))

    def test_conflicting_read_blocks_carry(self):
        reads = {(3, 120): [("9", 0.95)], (3, 140): [("9", 0.95)]}
        D, B, T, I = self.crossing(reads)
        out, _ = nc.conserve(D, B, {}, T, I)
        self.assertNotIn((150, 3), out["drawn"])

    def test_far_restart_is_not_linked(self):
        spans = {1: (0, 99, 10, 120), 3: (105, 200, 40, 120), 2: (300, 400, 60, 60)}
        D, B, T, I = scene(spans, {1: ("7", "piece_confirmed"), 2: ("3", "piece_confirmed")})
        out, _ = nc.conserve(D, B, {}, T, I)
        self.assertNotIn((150, 3), out["drawn"])

    def test_kit_stretch_restored_only_without_overlap(self):
        spans = {1: (0, 99, 10, 120), 2: (300, 400, 60, 60)}
        named = {1: ("7", "single_digit_clean"), 2: ("3", "piece_confirmed")}
        report = dict(named=[dict(tid=1, digit="7", unsupported_frames=list(range(40, 50)))])
        for overlap, restored in (((), True), (((45, 1),), False)):
            D, B, T, I = scene(spans, named, overlap=overlap)
            for f in range(40, 50):
                del D["drawn"][(f, 1)]
            out, _ = nc.conserve(D, B, report, T, I)
            self.assertEqual((45, 1) in out["drawn"], restored)

    def test_name_once_per_frame(self):
        D, B, T, I = self.crossing()
        for f in range(160, 201):
            D["drawn"][(f, 99)] = ("7", "piece_confirmed")
        out, _ = nc.conserve(D, B, {}, T, I)
        seen = [(f, v[0]) for (f, _), v in out["drawn"].items() if v]
        self.assertEqual(len(seen), len(set(seen)))

    def test_nanmedian(self):
        X = np.array([[1, np.nan, np.nan], [3, 2, np.nan], [2, 4, np.nan]])
        np.testing.assert_allclose(nc.nanmedian(X), [2, 3, np.nan])


if __name__ == "__main__":
    unittest.main()
