import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import duplicate_box_suppress as dbs


def scene(kind="duplicate", move=True):
    frames, drawn = [], {}
    for fi in range(100):
        x = 100 + (fi * 5 if move else 0)
        ts = []
        # The unnamed box starts first; the named track then appears on the same player.
        if 10 <= fi < 85 and fi not in (40, 41, 42):
            ts.append(dict(track_id=11, bbox=[x, 100, x + 70, 270], conf=.55, team="A",
                           roster_confirmed=True, roster_profile=dict(jersey_number="8")))
            drawn[(fi, 11)] = ("8", "confirmed")
        if kind == "distinct":
            other = [x + 45, 145, x + 115, 315]
        elif kind == "separate":
            other = [x + 45 + max(0, fi - 30) * 4, 96, x + 115 + max(0, fi - 30) * 4, 270]
        else:
            # Offset boxes: lower overlap, but the feet stay on the same line.
            other = ([x + 38, 90, x + 108, 272] if fi < 14 else [x + 52, 90, x + 122, 272])
        team = "B" if kind == "opponent" else "A"
        t = dict(track_id=22, bbox=other, conf=.7, team=team)
        if kind == "named":
            drawn[(fi, 22)] = ("9", "confirmed")
        if kind == "independent" or fi >= 0:
            ts.append(t)
        frames.append(dict(win_frame=fi, tracks=ts))
    if kind == "independent":
        # Another real player was visible before the unnamed track arrived near it.
        for f in frames[:10]:
            x = 100 + (f["win_frame"] * 5 if move else 0)
            f["tracks"].append(dict(track_id=11, bbox=[x - 40, 100, x + 30, 270], conf=.55,
                                    team="A", roster_confirmed=True,
                                    roster_profile=dict(jersey_number="8")))
            drawn[(f["win_frame"], 11)] = ("8", "confirmed")
    for fi in range(100, 150):
        x = 100 + (fi * 5 if move else 0)
        frames.append(dict(win_frame=fi, tracks=[dict(
            track_id=11, bbox=[x, 100, x + 70, 270], conf=.55, team="A",
            roster_confirmed=True, roster_profile=dict(jersey_number="8"))]))
        drawn[(fi, 11)] = ("8", "confirmed")
    return dict(frames=frames), dict(drawn=drawn)


def state(T, fi, tid=22):
    return next(t for t in T["frames"][fi]["tracks"] if t["track_id"] == tid)


class LongerDuplicateTest(unittest.TestCase):
    def test_removes_longer_offset_duplicate_when_named_player_remains(self):
        T, D = scene()
        before = copy.deepcopy(D)
        rep = dbs.suppress(T, D)
        for fi in range(10, 85):
            if fi in (40, 41, 42):
                self.assertGreater(state(T, fi)["conf"], .3)
            else:
                self.assertEqual(state(T, fi)["conf"], 0.0, fi)
                self.assertEqual(state(T, fi)["dup_box_suppressed_by"], 11)
        # Preserve the only visible box before and after the named track is present.
        for fi in list(range(10)) + list(range(85, 100)):
            self.assertGreater(state(T, fi)["conf"], .3)
        self.assertEqual(D, before)
        self.assertGreater(rep["suppressed_frames"], 60)

    def test_preserves_second_player_at_different_depth(self):
        for move in (False, True):
            T, D = scene("distinct", move=move)
            dbs.suppress(T, D)
            self.assertTrue(all(state(T, fi)["conf"] > .3 for fi in range(100)))

    def test_preserves_player_who_moves_away(self):
        T, D = scene("separate")
        dbs.suppress(T, D)
        self.assertTrue(all(state(T, fi)["conf"] > .3 for fi in range(100)))

    def test_preserves_independent_stationary_player(self):
        T, D = scene("independent", move=False)
        dbs.suppress(T, D)
        self.assertTrue(all(state(T, fi)["conf"] > .3 for fi in range(100)))

    def test_preserves_named_and_other_team_boxes(self):
        for kind in ("named", "opponent"):
            T, D = scene(kind)
            dbs.suppress(T, D)
            self.assertTrue(all(state(T, fi)["conf"] > .3 for fi in range(100)), kind)


if __name__ == "__main__":
    unittest.main()

