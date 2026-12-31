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
        # game A 971/972: two same-team players side by side, moving together.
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
        # game B 2298/656 at frame 18820: one player behind another.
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


def named(num):
    return dict(roster_confirmed=True, roster_profile=dict(jersey_number=str(num), player_name="x", team="A"))


class PlayerDuplicateTest(unittest.TestCase):
    def resolve(self, frames, bands, hair=None):
        import one_player_one_box as opob
        T = dict(frames=frames)
        report = opob.resolve(T, dict(drawn={}), bands=bands, hair=hair)
        return T, report

    def _bands(self, frames, tid, shirt, sock):
        rows = []
        for fr in frames:
            fi = fr["win_frame"]
            rows.append([fi, tid, 0, 0, shirt[0], shirt[1], shirt[2], shirt[0], shirt[1], shirt[2], sock[0], sock[1], sock[2]])
        return rows

    def test_new_unnamed_duplicate_on_named_player_is_removed_and_name_stays(self):
        frames = []
        # Established named player, then a new overlapping track that later takes the name.
        for fi in range(1493, 1568):
            frames.append(dict(win_frame=fi, tracks=[
                box(706, 530, 384, 50, 132, "A", conf=0.75, **named(3)),
            ]))
        for fi in range(1568, 1595):
            frames.append(dict(win_frame=fi, tracks=[
                box(706, 530, 384, 50, 132, "A", conf=0.71, **named(3)),
                box(754, 518, 394, 36, 122, "A", conf=0.47),
            ]))
        for fi in range(1595, 1614):
            frames.append(dict(win_frame=fi, tracks=[
                box(754, 515, 407, 46, 120, "A", conf=0.62, **named(3)),
            ]))
        for fi in range(1614, 1653):
            if fi in range(1628, 1631) or fi in range(1635, 1643):
                frames.append(dict(win_frame=fi, tracks=[
                    box(754, 512, 418, 40, 114, "A", conf=0.60, **named(3)),
                ]))
                continue
            frames.append(dict(win_frame=fi, tracks=[
                box(754, 512, 418, 40, 114, "A", conf=0.60, **named(3)),
                box(706, 526, 404, 44, 132, "A", conf=0.55),
            ]))
        bands = self._bands(frames, 706, (120, 8, 0), (114, 2, -12)) + self._bands(frames, 754, (118, 7, -2), (112, 3, -14))
        hair = []
        for fr in frames:
            fi = fr["win_frame"]
            for tid in (706, 754):
                hair.append([fi, tid, 40, 8, 6, 0.4, 0.5, 50])
        T, _ = self.resolve(frames, bands, hair)
        by_frame = {fr["win_frame"]: {t["track_id"]: t for t in fr["tracks"]} for fr in T["frames"]}
        for fi in range(1568, 1595):
            self.assertTrue(drawn(by_frame[fi][706]), fi)
            self.assertFalse(drawn(by_frame[fi][754]), fi)
            self.assertEqual(by_frame[fi][706]["roster_profile"]["jersey_number"], "3")
        for fi in list(range(1614, 1628)) + list(range(1643, 1653)):
            self.assertTrue(drawn(by_frame[fi][754]), fi)
            self.assertFalse(drawn(by_frame[fi][706]), fi)
            self.assertEqual(by_frame[fi][754]["roster_profile"]["jersey_number"], "3")

    def test_set_piece_unnamed_overlap_is_kept_when_neither_track_is_new(self):
        frames = []
        for fi in range(20489, 20783):
            frames.append(dict(win_frame=fi, tracks=[
                box(2559, 300, 180, 52, 172, "A", conf=0.6),
                box(797, 500, 180, 60, 186, "A", conf=0.7, **named(20)),
            ]))
        for i, fi in enumerate(range(20783, 20827)):
            frames.append(dict(win_frame=fi, tracks=[
                box(2559, 300 + i, 180, 52, 172, "A", conf=0.38),
                box(797, 318 + i, 184, 60, 186, "A", conf=0.66, **named(20)),
            ]))
        bands = self._bands(frames, 2559, (100, 10, -12), (60, 6, -6)) + self._bands(frames, 797, (102, 10, -10), (55, 8, -8))
        T, _ = self.resolve(frames, bands, None)
        for fr in T["frames"]:
            if fr["win_frame"] < 20783:
                continue
            by = {t["track_id"]: t for t in fr["tracks"]}
            self.assertTrue(drawn(by[2559]), fr["win_frame"])
            self.assertTrue(drawn(by[797]), fr["win_frame"])
