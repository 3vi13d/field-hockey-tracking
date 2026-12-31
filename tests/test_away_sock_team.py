import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import away_sock_team as ast


def band_rows():
    rows = []
    # home: blue shirt a* 10, blue socks a* 5, b* -14
    # away: white shirt a* 3, pink socks a* 20.5, b* 9
    for i in range(30):
        rows.append([i, 1, 0, 0, 138, 10, -7, 139, 8, 1, 129, 5, -14])
        rows.append([i, 2, 1, 0, 219, 3, 5, 157, 5, 10, 151, 20.5, 9])
    return np.asarray(rows, float)


def box(fi, tid, team, shirt, sock, name=None):
    t = dict(track_id=tid, team=team, conf=0.9)
    if name:
        t["roster_confirmed"] = True
        t["confirmed_jersey"] = name
        t["roster_profile"] = dict(jersey_number=name, player_name="team A Player", team="A")
    row = [fi, tid, 0 if team == "A" else 1, 0, shirt[0], shirt[1], shirt[2], 90, 2, 0, sock[0], sock[1], sock[2]]
    return t, row


class AwaySockTeamTest(unittest.TestCase):
    def setUp(self):
        self.kit = ast.learn_kit_colours(band_rows())

    def test_shadowed_white_shirt_away_socks_moves_to_b(self):
        # shadowed white shirt, pink socks: shirt a* 3, sock a* 25, sock b* 0
        self.assertTrue(ast.box_moves_to_away("A", "A", (141, 3, -10), (78, 25, 0), self.kit))
        # weaker shadowed pink socks, as on the 05:14 opposition #5
        self.assertTrue(ast.box_moves_to_away("A", "A", (124, 2, -15), (68, 10, -5), self.kit))

    def test_blue_socks_stay_a(self):
        self.assertFalse(ast.box_moves_to_away("A", "A", (159, 6, -1.5), (133, 14, -35), self.kit))

    def test_shadowed_blue_team_a_player_stays_a(self):
        # dark blue shirt keeps a high shirt a*, even when socks are hard to read
        self.assertFalse(ast.box_moves_to_away("A", "A", (80, 11, -16), (70, 6, -18), self.kit))
        self.assertTrue(ast.shirt_is_home_blue(11, self.kit))

    def test_mixed_track_keeps_blue_stretch(self):
        frames = []
        rows = [band_rows()]
        drawn = {}
        whites = []
        for fi in range(1610, 1622):
            white, wrow = box(fi, 787, "A", (119, 3, -6), (145, 36, 0), name="13")
            whites.append(white)
            frames.append(dict(win_frame=fi, tracks=[white]))
            rows.append(np.asarray([wrow], float))
            drawn[(fi, 787)] = ("13", "piece_confirmed")
        blue, brow = box(1842, 787, "A", (141, 11, -16), (131, 6, -31), name="13")
        frames.append(dict(win_frame=1842, tracks=[blue]))
        rows.append(np.asarray([brow], float))
        drawn[(1842, 787)] = ("13", "piece_confirmed")
        T = dict(frames=frames)
        D = dict(drawn=drawn)
        rep = ast.apply(T, D, np.vstack(rows))
        self.assertTrue(all(w["team"] == "B" for w in whites))
        self.assertTrue(all(w.get("roster_profile") is None for w in whites))
        self.assertEqual(blue["team"], "A")
        self.assertEqual(blue["roster_profile"]["jersey_number"], "13")
        self.assertEqual(D["drawn"][(1842, 787)][0], "13")
        self.assertEqual(rep["moved_boxes"], len(whites))

    def test_isolated_away_reading_inside_blue_track_stays_a(self):
        frames = []
        rows = [band_rows()]
        boxes = []
        for fi in range(100, 120):
            if fi in (108, 109, 110):
                t, row = box(fi, 4, "A", (144, 5, 13), (171, 9, 1), name="2")
            else:
                t, row = box(fi, 4, "A", (140, 11, -16), (129, 5, -18), name="2")
            boxes.append(t)
            frames.append(dict(win_frame=fi, tracks=[t]))
            rows.append(np.asarray([row], float))
        T = dict(frames=frames)
        D = dict(drawn={(fi, 4): ("2", "piece_confirmed") for fi in range(100, 120)})
        rep = ast.apply(T, D, np.vstack(rows))
        self.assertTrue(all(t["team"] == "A" for t in boxes))
        self.assertTrue(all(t["roster_profile"]["jersey_number"] == "2" for t in boxes))
        self.assertEqual(rep["moved_boxes"], 0)

    def test_umpire_and_goalkeeper_stay(self):
        self.assertFalse(ast.box_moves_to_away("A", "umpire", (141, 3, -10), (78, 25, 0), self.kit))
        self.assertFalse(ast.box_moves_to_away("A", "gk", (141, 3, -10), (78, 25, 0), self.kit))

    def test_guard_flags_team_a_or_named_away_kit(self):
        frames = []
        rows = [band_rows()]
        drawn = {}
        for fi in range(10520, 10532):
            bad, brow = box(fi, 1549, "A", (145, 3, -11), (79, 27, 0), name="13")
            ok, orow = box(fi, 282, "B", (238, 2, 5), (160, 23.5, 8))
            frames.append(dict(win_frame=fi, tracks=[bad, ok]))
            rows.append(np.asarray([brow, orow], float))
            drawn[(fi, 1549)] = ("13", "piece_confirmed")
        T = dict(frames=frames)
        D = dict(drawn=drawn)
        hits = ast.violations(T, D, np.vstack(rows))
        self.assertTrue(hits)
        self.assertTrue(all(h[1] == 1549 for h in hits))
        ast.apply(T, D, np.vstack(rows))
        self.assertEqual(ast.violations(T, D, np.vstack(rows)), [])


    def test_vectorized_index_matches_sample_classification(self):
        rng = np.random.default_rng(15)
        rows = np.repeat(band_rows()[:1], 200, axis=0)
        rows[:, 0] = np.arange(200)
        rows[:120, 4:7] = (141, 3, -10)
        rows[:120, 7:10] = (90, 2, 0)
        rows[:120, 10:13] = (78, 25, 0)
        rows[120:, 4:13] += rng.normal(0, 18, size=(80, 9))
        rows[::17, 3] = 1
        rows[::19, 4:7] = np.nan
        rows[1, 1] = 1
        duplicate = rows[2:3].copy()
        duplicate[:, 3] = 1
        rows = np.vstack([rows, duplicate])
        kit = ast.learn_kit_colours(band_rows())
        index, candidate = ast._classified_index(rows, kit)
        original = ast._index(rows)
        self.assertEqual(candidate, {1})
        labels = set()
        for key, row in original.items():
            expected = ast.classify_sample(row, kit)
            labels.add(expected)
            self.assertEqual(index.get(key, "weak"), expected, key)
        self.assertEqual(labels, {"weak", "home", "away"})


if __name__ == "__main__":
    unittest.main()
