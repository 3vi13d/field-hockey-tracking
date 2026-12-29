import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import regression_cases as rc

CASES = os.path.abspath(os.path.join(HERE, "..", "configs", "game_b_regression_cases.json"))


def tracks_bb(frames):
    """frames: {fi: [(tid, team, bbox[, conf[, staff]])]} """
    out = []
    for fi, rows in frames.items():
        ts = []
        for r in rows:
            t = {"track_id": r[0], "team": r[1], "bbox": r[2]}
            if len(r) > 3:
                t["conf"] = r[3]
            if len(r) > 4:
                t["staff"] = r[4]
            ts.append(t)
        out.append({"win_frame": fi, "tracks": ts})
    return rc.index_tracks({"frames": out})


def tracks(frames):
    """frames: {fi: [(tid, team)]}"""
    return rc.index_tracks({"frames": [
        {"win_frame": fi, "tracks": [{"track_id": tid, "team": team, "bbox": [0, 0, 10, 10]} for tid, team in rows]}
        for fi, rows in frames.items()]})


class DnRegressionCasesTest(unittest.TestCase):
    def setUp(self):
        self.cases = rc.load_cases(CASES)

    def by_id(self, rows):
        return {r["id"]: r for r in rows}

    def test_case_file_has_all_cases(self):
        ids = [c["id"] for c in self.cases["cases"]]
        original = [cid for cid in ids if not cid.startswith("game_b_single_digit_")]
        self.assertEqual(len(original), 18)
        for cid in ("game_b_0141_visible_numbers_named", "game_b_0147_t106_umpire_not_player", "game_b_0147_t933_p13_13", "game_b_0020_p13_lost_name_carried",
                    "game_b_0435_gk_tag_wrong_player", "game_b_0435_t292_umpire_not_player", "game_b_0506_two_gk_same_end",
                    "game_b_0506_t315_coach_not_player"):
            self.assertIn(cid, ids)
        coach = next(c for c in self.cases["cases"] if c["id"] == "game_b_0506_t315_coach_not_player")
        self.assertEqual(coach["checks"][0]["expect_role"], "coach / non-player")
        self.assertEqual(len(set(ids)), len(ids))
        self.assertIn("game A", self.cases["about"])
        self.assertNotIn("tam_vs_", json.dumps(self.cases))

    def test_named_check_pass_partial_fail(self):
        fr = {fi: [(5, "A")] for fi in range(75, 106)}
        idx = tracks(fr)
        good = {(fi, 5): ("3", "x") for fi in fr}
        self.assertEqual(self.by_id(rc.score_cases(self.cases, good, idx))["game_b_0003_t5_p3_3"]["status"], "pass")
        some = {(fi, 5): ("3", "x") for fi in list(fr)[:10]}
        self.assertEqual(self.by_id(rc.score_cases(self.cases, some, idx))["game_b_0003_t5_p3_3"]["status"], "partial")
        self.assertEqual(self.by_id(rc.score_cases(self.cases, {}, idx))["game_b_0003_t5_p3_3"]["status"], "fail")

    def test_team_check_and_umpire(self):
        fr = {fi: [(725, "B"), (27, "umpire")] for fi in range(800, 824)}
        for fi in range(1524, 1561):
            fr.setdefault(fi, []).append((27, "umpire"))
        res = self.by_id(rc.score_cases(self.cases, {}, tracks(fr)))
        self.assertEqual(res["game_b_0027_t725_game_b_not_tam"]["status"], "pass")
        self.assertEqual(res["game_b_0050_t27_umpire_not_player"]["status"], "pass")
        fr2 = {fi: [(725, "A")] for fi in range(800, 824)}
        for fi in range(1524, 1561):
            fr2.setdefault(fi, []).append((27, "B"))
        res2 = self.by_id(rc.score_cases(self.cases, {}, tracks(fr2)))
        self.assertEqual(res2["game_b_0027_t725_game_b_not_tam"]["status"], "fail")
        self.assertEqual(res2["game_b_0050_t27_umpire_not_player"]["status"], "fail")

    def test_swap_needs_p14_not_p13_and_real_p13_named(self):
        # #14 (track 1) and the real #13 (track 9) are different players, so their boxes do not overlap
        fr = {fi: [(1, "A", [0, 0, 10, 10]), (9, "A", [50, 0, 60, 10])] for fi in range(648, 751)}
        idx_bb = tracks_bb(fr)
        fr = {fi: [(1, "A"), (9, "A")] for fi in range(648, 751)}
        idx = idx_bb
        wrong = {(fi, 1): ("13", "x") for fi in fr}
        res = self.by_id(rc.score_cases(self.cases, wrong, idx))["game_b_0020_p13_p14_swap"]
        self.assertEqual(res["status"], "fail")
        fixed = {(fi, 1): ("14", "x") for fi in fr}
        fixed.update({(fi, 9): ("13", "x") for fi in fr})
        self.assertEqual(self.by_id(rc.score_cases(self.cases, fixed, idx))["game_b_0020_p13_p14_swap"]["status"], "pass")
        # #14 unnamed (not called #13) and the real #13 named: passes
        unnamed_p14 = {(fi, 9): ("13", "x") for fi in fr}
        self.assertEqual(self.by_id(rc.score_cases(self.cases, unnamed_p14, idx))["game_b_0020_p13_p14_swap"]["status"], "pass")
        # #14 no longer called #13, but the real #13 still unnamed: partial
        half = {(fi, 1): ("14", "x") for fi in fr}
        self.assertEqual(self.by_id(rc.score_cases(self.cases, half, idx))["game_b_0020_p13_p14_swap"]["status"], "partial")

    def test_unnamed_duplicate_box_on_p14_counts_as_fail(self):
        # 48 and 803 overlap on #14; 803 unnamed while 48 is named must fail that frame
        fr, drawn = {}, {}
        for fi in range(1484, 1546):
            fr[fi] = [(48, "A", [100, 100, 140, 220]), (803, "A", [104, 102, 142, 222])]
            drawn[(fi, 48)] = ("14", "x")
            drawn[(fi, 803)] = ("14", "x")
        self.assertEqual(self.by_id(rc.score_cases(self.cases, drawn, tracks_bb(fr)))["game_b_0050_p14_carry_over"]["status"], "pass")
        for fi in range(1484, 1546):
            drawn.pop((fi, 803))
        self.assertEqual(self.by_id(rc.score_cases(self.cases, drawn, tracks_bb(fr)))["game_b_0050_p14_carry_over"]["status"], "fail")
        # only the duplicate drawn, unnamed: fail; named: pass
        fr2 = {fi: [(803, "A", [104, 102, 142, 222])] for fi in range(1484, 1546)}
        self.assertEqual(self.by_id(rc.score_cases(self.cases, {}, tracks_bb(fr2)))["game_b_0050_p14_carry_over"]["status"], "fail")
        d2 = {(fi, 803): ("14", "x") for fi in fr2}
        self.assertEqual(self.by_id(rc.score_cases(self.cases, d2, tracks_bb(fr2)))["game_b_0050_p14_carry_over"]["status"], "pass")

    def test_name_below_draw_cutoff_or_off_team_a_is_not_drawn(self):
        fr = {fi: [(5, "A", [0, 0, 10, 10], 0.2)] for fi in range(75, 106)}
        drawn = {(fi, 5): ("3", "x") for fi in fr}
        self.assertEqual(self.by_id(rc.score_cases(self.cases, drawn, tracks_bb(fr)))["game_b_0003_t5_p3_3"]["status"], "absent")
        fr = {fi: [(5, "B", [0, 0, 10, 10])] for fi in range(75, 106)}
        self.assertEqual(self.by_id(rc.score_cases(self.cases, drawn, tracks_bb(fr)))["game_b_0003_t5_p3_3"]["status"], "fail")

    def test_two_gk_tags_and_coach(self):
        fr = {fi: [(328, "gk", [0, 0, 10, 10]), (333, "gk", [50, 0, 60, 10]), (315, "B", [90, 90, 99, 99])] for fi in range(9196, 9257)}
        for fi in range(9154, 9196):
            fr[fi] = [(328, "gk", [0, 0, 10, 10]), (315, "B", [90, 90, 99, 99])]
        res = self.by_id(rc.score_cases(self.cases, {}, tracks_bb(fr)))
        self.assertEqual(res["game_b_0506_two_gk_same_end"]["status"], "fail")
        self.assertEqual(res["game_b_0506_t315_coach_not_player"]["status"], "fail")
        fr2 = {fi: [(333, "gk", [0, 0, 10, 10]), (315, "B", [90, 90, 99, 99], 0.0, True)] for fi in fr}
        res2 = self.by_id(rc.score_cases(self.cases, {}, tracks_bb(fr2)))
        self.assertEqual(res2["game_b_0506_two_gk_same_end"]["status"], "pass")
        self.assertEqual(res2["game_b_0506_t315_coach_not_player"]["status"], "pass")
        # one GK drawn far from both goals fails the near-goal rule
        pitch = {(fi, 333): (45.0, 25.0) for fi in fr2}
        res3 = self.by_id(rc.score_cases(self.cases, {}, tracks_bb(fr2), pitch))
        self.assertEqual(res3["game_b_0506_two_gk_same_end"]["status"], "fail")

    def test_gk_tag_on_wrong_player(self):
        bad = {fi: [(301, "gk", [0, 0, 10, 10]), (295, "B", [50, 0, 60, 10])] for fi in range(8212, 8259)}
        good = {fi: [(301, "B", [0, 0, 10, 10]), (295, "gk", [50, 0, 60, 10])] for fi in range(8212, 8259)}
        self.assertEqual(self.by_id(rc.score_cases(self.cases, {}, tracks_bb(bad)))["game_b_0435_gk_tag_wrong_player"]["status"], "fail")
        self.assertEqual(self.by_id(rc.score_cases(self.cases, {}, tracks_bb(good)))["game_b_0435_gk_tag_wrong_player"]["status"], "pass")

    def test_pitch_fallback_finds_renumbered_track(self):
        fr = {fi: [(5005, "A")] for fi in range(75, 106)}
        idx = tracks(fr)
        drawn = {(fi, 5005): ("3", "x") for fi in fr}
        pitch = {(fi, 5005): (41.0, 23.0) for fi in fr}
        self.assertEqual(self.by_id(rc.score_cases(self.cases, drawn, idx))["game_b_0003_t5_p3_3"]["status"], "absent")
        self.assertEqual(self.by_id(rc.score_cases(self.cases, drawn, idx, pitch))["game_b_0003_t5_p3_3"]["status"], "pass")

    def test_trade_off_lists_gains_and_losses(self):
        base = [dict(id="a", status="fail"), dict(id="b", status="pass"), dict(id="c", status="partial")]
        new = [dict(id="a", status="pass"), dict(id="b", status="fail"), dict(id="c", status="fail")]
        t = rc.trade_off({"v6.16d": base, "new": new}, "v6.16d")["new"]
        self.assertEqual(t["gained"], ["a"])
        self.assertEqual(t["lost"], ["b"])
        self.assertEqual(t["worsened"], ["c"])
        self.assertEqual(t["passed"], 1)


    def test_0141_track84_requires_24_p24(self):
        case = next(c for c in self.cases["cases"] if c["id"] == "game_b_0141_visible_numbers_named")
        check = next(c for c in case["checks"] if c["id"] == "t84")
        self.assertEqual((check["expect_number"], check["expect_name"]), ("24", "#24"))
        self.assertNotIn("expect_named_one_of", check)
        f0, f1 = case["frames"]
        idx = tracks({fi: [(84, "A")] for fi in range(f0, f1 + 1)})
        for value, expected in (("24", "pass"), ("4", "fail"), ("20", "fail"), ("13", "fail"), (None, "fail")):
            drawn = {(fi, 84): (value, "x") for fi in range(f0, f1 + 1)} if value else {}
            with self.subTest(value=value):
                self.assertEqual(rc.score_check(check, case, drawn, idx)["status"], expected)

if __name__ == "__main__":
    unittest.main()
