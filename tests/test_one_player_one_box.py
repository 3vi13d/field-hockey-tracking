"""Failing tests for the final one-player-one-box resolver (#28)."""
import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def box(tid, x, y, w, h, team, conf=0.8, **extra):
    t = dict(track_id=tid, bbox=[x, y, x + w, y + h], conf=conf, team=team)
    t.update(extra)
    return t


def drawn(t):
    return t.get("conf", 1) >= 0.30 and not t.get("staff")


class OnePlayerOneBoxTest(unittest.TestCase):
    def resolve(self, frames):
        import one_player_one_box as opob
        T = dict(frames=frames)
        report = opob.resolve(T, dict(drawn={}))
        return T, report

    def test_same_umpire_duplicate_is_removed_and_detected_box_stays(self):
        frames = []
        for fi in range(9285, 9292):
            frames.append(dict(win_frame=fi, tracks=[
                box(312, 100, 80, 50, 110, "umpire", conf=0.62, interpolated=True, umpire_label="Umpire 1"),
                box(336, 118, 84, 42, 100, "umpire", conf=0.76, umpire_label="Umpire 1"),
            ]))
        T, _ = self.resolve(frames)
        for fr in T["frames"]:
            by = {t["track_id"]: t for t in fr["tracks"]}
            self.assertTrue(drawn(by[336]), fr["win_frame"])
            self.assertFalse(drawn(by[312]), fr["win_frame"])

    def test_two_different_umpires_keep_both_boxes(self):
        frames = []
        for fi in range(30587, 30611):
            frames.append(dict(win_frame=fi, tracks=[
                box(1110, 200, 100, 80, 180, "umpire", conf=0.56, umpire_label="Umpire 1"),
                box(1111, 220, 190, 70, 140, "umpire", conf=0.36, umpire_label="Umpire 2"),
            ]))
        T, _ = self.resolve(frames)
        for fr in T["frames"]:
            by = {t["track_id"]: t for t in fr["tracks"]}
            self.assertTrue(drawn(by[1110]), fr["win_frame"])
            self.assertTrue(drawn(by[1111]), fr["win_frame"])

    def test_two_real_overlapping_players_keep_both_boxes(self):
        # MC 971/972: two same-team players side by side, moving together.
        frames = []
        for i, fi in enumerate(range(26025, 26099)):
            x = 400 + i
            frames.append(dict(win_frame=fi, tracks=[
                box(971, x, 200, 48, 122, "A", conf=0.7),
                box(972, x + 22, 204, 34, 114, "A", conf=0.8, roster_confirmed=True,
                    roster_profile=dict(jersey_number="20")),
            ]))
        T, _ = self.resolve(frames)
        for fr in T["frames"]:
            by = {t["track_id"]: t for t in fr["tracks"]}
            self.assertTrue(drawn(by[971]), fr["win_frame"])
            self.assertTrue(drawn(by[972]), fr["win_frame"])

    def test_depth_stacked_real_players_keep_both_boxes(self):
        # DN 2298/656 at frame 18820: one player behind another.
        frames = []
        for i, fi in enumerate(range(18800, 18840)):
            frames.append(dict(win_frame=fi, tracks=[
                box(2298, 700 + i, 490, 36, 96, "B", conf=0.7),
                box(656, 708 + i, 556, 54, 108, "B", conf=0.8),
            ]))
        T, _ = self.resolve(frames)
        for fr in T["frames"]:
            by = {t["track_id"]: t for t in fr["tracks"]}
            self.assertTrue(drawn(by[2298]), fr["win_frame"])
            self.assertTrue(drawn(by[656]), fr["win_frame"])

    def test_set_piece_and_close_players_keep_both_boxes(self):
        frames = []
        for i, fi in enumerate(range(20790, 20820)):
            frames.append(dict(win_frame=fi, tracks=[
                box(2559, 300 + i, 180, 52, 172, "A", conf=0.8, roster_confirmed=True,
                    roster_profile=dict(jersey_number="5")),
                box(797, 318 + i, 184, 60, 186, "A", conf=0.7, roster_confirmed=True,
                    roster_profile=dict(jersey_number="20")),
                box(760, 700 + i, 220, 56, 132, "A", conf=0.8),
                box(809, 724 + i, 226, 57, 143, "A", conf=0.7),
            ]))
        T, _ = self.resolve(frames)
        for fr in T["frames"]:
            by = {t["track_id"]: t for t in fr["tracks"]}
            for tid in (2559, 797, 760, 809):
                self.assertTrue(drawn(by[tid]), (fr["win_frame"], tid))

    def test_cross_team_box_on_other_player_is_kept_when_kit_is_unclear(self):
        frames = []
        for fi in range(1186, 1215):
            frames.append(dict(win_frame=fi, tracks=[
                box(777, 500, 200, 62, 184, "B", conf=0.7),
                box(38, 520, 210, 86, 160, "A", conf=0.8, roster_confirmed=True,
                    roster_profile=dict(jersey_number="3")),
            ]))
        T, _ = self.resolve(frames)
        for fr in T["frames"]:
            by = {t["track_id"]: t for t in fr["tracks"]}
            self.assertTrue(drawn(by[777]), fr["win_frame"])
            self.assertTrue(drawn(by[38]), fr["win_frame"])


if __name__ == "__main__":
    unittest.main()
