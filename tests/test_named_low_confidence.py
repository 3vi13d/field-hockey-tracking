import json
import os
import tempfile
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import named_low_confidence as nlc


def box(tid, conf, **kw):
    t = dict(track_id=tid, bbox=[10, 10, 40, 80], conf=conf, team="A")
    t.update(kw)
    return t


def named(tid, conf, number, **kw):
    return box(tid, conf, roster_confirmed=True, confirmed_jersey=number,
               roster_profile=dict(jersey_number=number, team="A"), **kw)


class NamedLowConfidenceTest(unittest.TestCase):
    def test_restores_named_box_below_draw_cutoff(self):
        T = dict(frames=[dict(win_frame=1, tracks=[named(48, 0.18, "14")])])
        D = dict(drawn={(1, 48): ("14", "piece_confirmed")})
        rep = nlc.keep_named(T, D)
        t = T["frames"][0]["tracks"][0]
        self.assertGreaterEqual(t["conf"], 0.30)
        self.assertEqual(t["low_conf_named_from_conf"], 0.18)
        self.assertEqual(rep["restored_frames"], 1)

    def test_leaves_unnamed_low_confidence_hidden(self):
        T = dict(frames=[dict(win_frame=1, tracks=[box(9, 0.18)])])
        nlc.keep_named(T, dict(drawn={}))
        self.assertEqual(T["frames"][0]["tracks"][0]["conf"], 0.18)

    def test_leaves_suppressed_zero_confidence_hidden(self):
        T = dict(frames=[dict(win_frame=1, tracks=[named(48, 0.0, "14", dup_box_suppressed_by=803)])])
        nlc.keep_named(T, dict(drawn={(1, 48): ("14", "x")}))
        self.assertEqual(T["frames"][0]["tracks"][0]["conf"], 0.0)

    def test_does_not_repeat_a_name_already_drawn(self):
        T = dict(frames=[dict(win_frame=1, tracks=[named(803, 0.42, "14"), named(48, 0.20, "14")])])
        nlc.keep_named(T, dict(drawn={(1, 803): ("14", "x"), (1, 48): ("14", "x")}))
        ts = {t["track_id"]: t for t in T["frames"][0]["tracks"]}
        self.assertEqual(ts[48]["conf"], 0.20)
        self.assertEqual(ts[803]["conf"], 0.42)

    def test_restores_only_one_box_when_two_low_boxes_share_a_name(self):
        T = dict(frames=[dict(win_frame=1, tracks=[named(48, 0.18, "14"), named(803, 0.21, "14")])])
        nlc.keep_named(T, dict(drawn={(1, 48): ("14", "x"), (1, 803): ("14", "x")}))
        ts = {t["track_id"]: t for t in T["frames"][0]["tracks"]}
        drawn = [t for t in ts.values() if t["conf"] >= 0.30]
        self.assertEqual(len(drawn), 1)
        self.assertEqual(drawn[0]["track_id"], 803)

    def test_leaves_staff_hidden(self):
        T = dict(frames=[dict(win_frame=1, tracks=[named(48, 0.18, "14", staff=True)])])
        nlc.keep_named(T, dict(drawn={(1, 48): ("14", "x")}))
        self.assertEqual(T["frames"][0]["tracks"][0]["conf"], 0.18)


class RosterGuardTest(unittest.TestCase):
    def guard(self, jersey):
        roster = dict(
            players={
                jersey: dict(first_name="Keeper", role="gk_only"),
                "31": dict(first_name="Other", role="outfield"),
            },
            goalkeepers=[dict(first_name="Second", jersey="42")],
            inactive=[dict(first_name="Former", jersey="55")],
        )
        with tempfile.TemporaryDirectory() as root:
            os.mkdir(os.path.join(root, "_pipeline"))
            with open(os.path.join(root, "_pipeline", "varsity_home_roster.json"), "w") as f:
                json.dump(roster, f)
            return nlc.load_roster_rules(root)

    def run_box(self, guard, number, team, profile=None, **kw):
        t = named(101, .21, number, **kw)
        t["team"] = team
        if profile is not None:
            t["roster_profile"].update(profile)
        T = dict(frames=[dict(win_frame=1, tracks=[t])])
        rep = nlc.keep_named(T, dict(drawn={(1, 101): (number, "x")}), roster_rules=guard)
        return t, rep

    def test_goalkeeper_only_player_is_not_restored_on_outfield_tracks(self):
        for number in ("30", "46"):
            guard = self.guard(number)
            for team in ("A", "B", "umpire"):
                t, rep = self.run_box(guard, number, team)
                self.assertEqual(t["conf"], .21)
                self.assertNotIn("low_conf_named_from_conf", t)
                self.assertEqual(rep["restored_frames"], 0)
                self.assertEqual(len(rep["blocked"]), 1)
            for team in ("gk", "A_gk", "gk_A"):
                t, _ = self.run_box(guard, number, team)
                self.assertEqual(t["conf"], .30)

    def test_roster_goalkeeper_list_and_inactive_players_are_guarded(self):
        guard = self.guard("30")
        for number in ("42", "55", "99"):
            t, _ = self.run_box(guard, number, "A")
            self.assertEqual(t["conf"], .21, number)
        t, _ = self.run_box(guard, "31", "A")
        self.assertEqual(t["conf"], .30)

    def test_conflicting_or_wrong_team_profile_is_not_restored(self):
        guard = self.guard("30")
        t, _ = self.run_box(guard, "31", "B")
        self.assertEqual(t["conf"], .21)
        t, _ = self.run_box(guard, "31", "A", profile=dict(jersey_number="30"))
        self.assertEqual(t["conf"], .21)

    def test_guard_chooses_another_eligible_box(self):
        guard = self.guard("30")
        bad = named(101, .28, "31")
        bad["team"] = "B"
        good = named(102, .20, "31")
        T = dict(frames=[dict(win_frame=1, tracks=[bad, good])])
        nlc.keep_named(T, dict(drawn={(1, 101): ("31", "x"), (1, 102): ("31", "x")}), roster_rules=guard)
        self.assertEqual(bad["conf"], .28)
        self.assertEqual(good["conf"], .30)


if __name__ == "__main__":
    unittest.main()
