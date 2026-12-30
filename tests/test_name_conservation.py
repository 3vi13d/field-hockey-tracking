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



    def test_within_piece_backfill_fills_unnamed_without_overwriting(self):
        spans = {1: (0, 80, 10, 120), 2: (100, 180, 50, 60)}
        D, B, T, I = scene(spans, {2: ('3', 'piece_confirmed')})
        # Track 1 confirmed only on frames 40..80
        for f in range(40, 81):
            D['drawn'][(f, 1)] = ('7', 'piece_confirmed')
        out, rep = nc.conserve(D, B, {}, T, I)
        self.assertEqual(rep['backfill']['changed'], 0)
        self.assertEqual(rep['backfill']['within_piece_frames'], 40)
        for f in range(0, 40):
            self.assertEqual(out['drawn'][(f, 1)], ('7', nc.BACKFILL_SOURCE))
        for f in range(40, 81):
            self.assertEqual(out['drawn'][(f, 1)], ('7', 'piece_confirmed'))

    def test_backward_handover_names_preceding_track(self):
        spans = {1: (0, 60, 10, 120), 2: (61, 130, 10.2, 120), 3: (200, 260, 50, 60)}
        D, B, T, I = scene(spans, {2: ('7', 'piece_confirmed'), 3: ('3', 'piece_confirmed')})
        out, rep = nc.conserve(D, B, {}, T, I)
        self.assertEqual(rep['backfill']['changed'], 0)
        self.assertGreater(rep['backfill']['backward_handover_frames'], 50)
        self.assertEqual(out['drawn'][(0, 1)], ('7', nc.BACKFILL_SOURCE))
        self.assertEqual(out['drawn'][(60, 1)], ('7', nc.BACKFILL_SOURCE))

    def test_multi_hop_chain_beyond_three_hops(self):
        # 5 sequential hops: 1 -> 2 -> 3 -> 4 -> 5 -> 6 (beyond the old 3-hop cap)
        spans = {
            1: (0, 49, 10, 120), 2: (50, 99, 10.1, 120), 3: (100, 149, 10.2, 120),
            4: (150, 199, 10.3, 120), 5: (200, 249, 10.4, 120), 6: (250, 299, 10.5, 120),
            9: (400, 499, 60, 60),
        }
        D, B, T, I = scene(spans, {1: ('7', 'piece_confirmed'), 9: ('3', 'piece_confirmed')})
        out, _ = nc.conserve(D, B, {}, T, I)
        self.assertEqual(out['drawn'][(275, 6)], ('7', nc.SOURCE))


if __name__ == "__main__":
    unittest.main()


def pan_scene(exit_edge="R", entry_edge="R", gap=110, reentry_hair=120, reads=None, held_elsewhere=False,
              earlier_name="14", exit_name="22", later_name="22"):
    """A named player leaves at a frame edge; the same track earlier carried another player, then an
    unnamed piece re-enters at an edge and is confirmed as the later name after a number cut."""
    W, HT = 1986, 1108
    exit_last = 700
    start = exit_last + gap
    cut = start + 110
    spans = {
        # tid: list of (start, end, edge, hair, name or None)
        10: [(exit_last - 80, exit_last, exit_edge, 120, exit_name)],
        20: [(start - 420, start - 180, None, 40, earlier_name),
             (start, cut - 1, entry_edge, reentry_hair, None),
             (cut, cut + 200, None, 120, later_name)],
        30: [(start - 420, cut + 200, None, 80, "3")],
        # Second confident sightings so each player's signature has a within-player scale.
        31: [(0, 60, None, 121, exit_name)],
        32: [(0, 60, None, 41, earlier_name)],
        33: [(0, 60, None, 81, "3")],
    }
    if held_elsewhere:
        spans[40] = [(start, cut - 1, None, 120, later_name)]
    n = cut + 260
    frames = [dict(win_frame=i, tracks=[]) for i in range(n)]
    # A box at the bottom edge sets the frame height, so mid-frame boxes are not read as edges.
    spans[50] = [(0, 5, "BOTTOM", 80, None)]
    pieces, piece_of, pitch, bands, hair = [], {}, [], [], []
    for tid, parts in spans.items():
        for a, b, edge, h, name in parts:
            p = len(pieces)
            fs = list(range(a, b + 1))
            pieces.append(dict(tid=tid, start=a, end=b, frames=fs))
            for f in fs:
                piece_of[(tid, f)] = p
                if edge == "BOTTOM":
                    bb = [900, HT - 160, 960, HT]
                elif edge == "R":
                    bb = [W - 90, 300, W - 10, 460]
                elif edge == "L":
                    bb = [8, 300, 88, 460]
                else:
                    bb = [900, 500, 960, 660]
                frames[f]["tracks"].append(dict(track_id=tid, team="A", conf=0.9, bbox=bb))
                pitch.append([f, tid, 30.0, 10.0, 1, 0, 0])
                bands.append([f, tid, 0, 0] + [100, h / 10, 0] * 3)
                if f % 3 == 0:
                    hair.append([f, tid, h, h / 20, h / 10, h / 1000, h / 500, h])
    drawn = {}
    for tid, parts in spans.items():
        for a, b, edge, h, name in parts:
            if name is not None:
                for f in range(a, b + 1):
                    drawn[(f, tid)] = (name, "piece_confirmed")
    inputs = dict(pitch=np.array(pitch, float), bands=np.array(bands, float), cluster_model=model(),
                  overlap=np.zeros((0, 2), int), reads=reads or {}, roster={"3", "7", "14", "22"},
                  hair=np.array(hair, float), keepers=(), fps=29.97)
    return dict(drawn=drawn), dict(pieces=pieces, piece_of=piece_of, split_log=[]), dict(frames=frames), inputs, start, cut


class PanReentryTest(unittest.TestCase):
    def reentry_labels(self, out, start, cut, tid=20):
        return [nc.label_of(out["drawn"].get((f, tid))) for f in range(start, cut)]

    def test_edge_reentry_takes_later_confirmed_name_backward(self):
        D, B, T, I, start, cut = pan_scene()
        out, rep = nc.conserve(D, B, {}, T, I)
        self.assertEqual(set(self.reentry_labels(out, start, cut)), {"22"})
        # Earlier identity on the same track is untouched.
        self.assertEqual(nc.label_of(out["drawn"][(start - 300, 20)]), "14")

    def test_known_frame_size_skips_scan_and_missing_size_falls_back(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import json
        import tempfile

        D, B, T, I, start, cut = pan_scene()
        fallback, _ = nc.conserve(D, B, {}, T, I)
        known = dict(I, frame_size=(1986, 1108))
        with patch.object(nc, "itemgetter", side_effect=AssertionError("scanned all boxes")):
            out, _ = nc.conserve(D, B, {}, T, known)
        self.assertEqual(out["drawn"], fallback["drawn"])
        self.assertEqual(set(self.reentry_labels(out, start, cut)), {"22"})

        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "game.json")
            with open(cfg, "w") as f:
                json.dump({"width": 1920, "height": 1080}, f)
            ra, ua = SimpleNamespace(game_config=cfg), SimpleNamespace(video=os.path.join(d, "missing.mp4"))
            self.assertEqual(nc.pipeline_frame_size(ra, ua, T), (1920.0, 1080.0))
            with open(cfg, "w") as f:
                json.dump({}, f)
            self.assertIsNone(nc.pipeline_frame_size(ra, ua, T))

    def test_noisy_kit_on_reentry_uses_continuous_confirmed_piece(self):
        D, B, T, I, start, cut = pan_scene()
        self.set_kit(I, 20, start, cut - 1)
        rows = I["bands"]
        mask = (rows[:, 1] == 20) & (rows[:, 0] >= start) & (rows[:, 0] < cut)
        m = nc.nanmedian(rows[mask][:, 4:13])
        self.assertEqual(nc.team_labels(m[0:3], model()["shirt"])[0], "B")
        out, rep = nc.conserve(D, B, {}, T, I)
        self.assertEqual(set(self.reentry_labels(out, start, cut)), {"22"})
        self.assertTrue(any(e["kind"] == "edge_reentry" for e in rep["backfill"]["events"]))

    def test_other_kit_on_reentry_and_confirmed_piece_stays_unnamed(self):
        D, B, T, I, start, cut = pan_scene()
        self.set_kit(I, 20, start, cut + 200)
        out, rep = nc.conserve(D, B, {}, T, I)
        self.assertFalse(any(e["kind"] == "edge_reentry" for e in rep["backfill"]["events"]))

    def set_kit(self, I, tid, lo, hi):
        rows = I["bands"]
        mask = (rows[:, 1] == tid) & (rows[:, 0] >= lo) & (rows[:, 0] < hi + 1)
        rows[mask, 4] = 49
        rows[mask, 10] = 49

    def test_no_same_name_exit_at_that_edge_stays_unnamed(self):
        D, B, T, I, start, cut = pan_scene(exit_edge="L")
        out, _ = nc.conserve(D, B, {}, T, I)
        self.assertEqual(set(self.reentry_labels(out, start, cut)), {None})

    def test_exit_outside_pan_window_stays_unnamed(self):
        D, B, T, I, start, cut = pan_scene(gap=900)
        out, _ = nc.conserve(D, B, {}, T, I)
        self.assertEqual(set(self.reentry_labels(out, start, cut)), {None})

    def test_reentry_more_like_earlier_identity_stays_unnamed(self):
        D, B, T, I, start, cut = pan_scene(reentry_hair=40)
        out, _ = nc.conserve(D, B, {}, T, I)
        self.assertEqual(set(self.reentry_labels(out, start, cut)), {None})

    def test_conflicting_read_blocks_edge_reentry(self):
        reads = {(20, 830): [("3", 0.95)], (20, 860): [("3", 0.95)]}
        D, B, T, I, start, cut = pan_scene(reads=reads)
        out, _ = nc.conserve(D, B, {}, T, I)
        self.assertEqual(set(self.reentry_labels(out, start, cut)), {None})

    def test_name_already_drawn_in_those_frames_blocks_edge_reentry(self):
        D, B, T, I, start, cut = pan_scene(held_elsewhere=True)
        out, _ = nc.conserve(D, B, {}, T, I)
        self.assertEqual(set(self.reentry_labels(out, start, cut)), {None})

    def test_reentry_away_from_edge_stays_unnamed(self):
        D, B, T, I, start, cut = pan_scene(entry_edge=None)
        out, _ = nc.conserve(D, B, {}, T, I)
        self.assertEqual(set(self.reentry_labels(out, start, cut)), {None})
