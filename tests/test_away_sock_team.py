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
        t["roster_profile"] = dict(jersey_number=name, player_name="Tam Player", team="A")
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

    def test_shadowed_blue_tam_player_stays_a(self):
        # dark blue shirt keeps a high shirt a*, even when socks are hard to read
        self.assertFalse(ast.box_moves_to_away("A", "A", (80, 11, -16), (70, 6, -18), self.kit))
        self.assertTrue(ast.shirt_is_home_blue(11, self.kit))

    def test_mixed_track_keeps_blue_stretch(self):
        white, wrow = box(1610, 787, "A", (119, 3, -6), (145, 36, 0), name="13")
        blue, brow = box(1842, 787, "A", (141, 7, -1), (131, 6, -31), name="13")
        T = dict(frames=[
            dict(win_frame=1610, tracks=[white]),
            dict(win_frame=1842, tracks=[blue]),
        ])
        D = dict(drawn={(1610, 787): ("13", "piece_confirmed"), (1842, 787): ("13", "piece_confirmed")})
        rows = np.vstack([band_rows(), np.asarray([wrow, brow], float)])
        rep = ast.apply(T, D, rows)
        self.assertEqual(white["team"], "B")
        self.assertIsNone(white.get("roster_profile"))
        self.assertIsNone(D["drawn"][(1610, 787)])
        self.assertEqual(blue["team"], "A")
        self.assertEqual(blue["roster_profile"]["jersey_number"], "13")
        self.assertEqual(D["drawn"][(1842, 787)][0], "13")
        self.assertEqual(rep["moved_boxes"], 1)

    def test_umpire_and_goalkeeper_stay(self):
        self.assertFalse(ast.box_moves_to_away("A", "umpire", (141, 3, -10), (78, 25, 0), self.kit))
        self.assertFalse(ast.box_moves_to_away("A", "gk", (141, 3, -10), (78, 25, 0), self.kit))

    def test_guard_flags_team_a_or_named_away_kit(self):
        bad, brow = box(10530, 1549, "A", (145, 3, -11), (79, 27, 0), name="13")
        ok, orow = box(10530, 282, "B", (238, 2, 5), (160, 23.5, 8))
        T = dict(frames=[dict(win_frame=10530, tracks=[bad, ok])])
        D = dict(drawn={(10530, 1549): ("13", "piece_confirmed")})
        rows = np.vstack([band_rows(), np.asarray([brow, orow], float)])
        hits = ast.violations(T, D, rows)
        self.assertEqual([(h[0], h[1]) for h in hits], [(10530, 1549)])
        ast.apply(T, D, rows)
        self.assertEqual(ast.violations(T, D, rows), [])


if __name__ == "__main__":
    unittest.main()
