"""Guard: a goalkeeper-only roster player is never named on an outfield track (#53).

The roster numbers here are deliberately not the current squad's, so the guard
checks the roster rule rather than one player.
"""
import json
import os
import sys
import tempfile
import unittest

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, SRC)
import gk_only_names as gko


def roster_root(tmp, keeper="42", role="gk_and_outfield", listed=True):
    roster = dict(
        players={
            keeper: dict(first_name="Keeper", role=role),
            "31": dict(first_name="Other", role="outfield"),
        },
        goalkeepers=[dict(first_name="Keeper", jersey=keeper)] if listed else [],
    )
    os.mkdir(os.path.join(tmp, "_pipeline"))
    with open(os.path.join(tmp, "_pipeline", "varsity_home_roster.json"), "w") as f:
        json.dump(roster, f)
    return tmp


def named_box(tid, number, team):
    return dict(track_id=tid, bbox=[0, 0, 10, 40], conf=0.9, team=team,
                roster_confirmed=True, confirmed_jersey=number,
                roster_profile=dict(jersey_number=number, team="A"))


def shown(t):
    rp = t.get("roster_profile") or {}
    if t.get("roster_confirmed") and rp.get("jersey_number") is not None:
        return str(rp["jersey_number"])
    return None


class GkOnlyGuardTest(unittest.TestCase):
    def test_roster_marks_goalkeeper_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            gk = gko.goalkeeper_only_numbers(roster_root(tmp))
        self.assertEqual(gk, {"42": "A"})

    def test_role_goalkeeper_only_without_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            gk = gko.goalkeeper_only_numbers(
                roster_root(tmp, keeper="30", role="gk_only", listed=False))
        self.assertEqual(gk, {"30": "A"})

    def test_gk_only_player_never_named_on_outfield_or_non_tam_track(self):
        for keeper in ("42", "30"):
            for team in ("A", "B", "umpire", None):
                T = dict(frames=[dict(win_frame=5, tracks=[
                    named_box(7, keeper, team)])])
                D = dict(drawn={(5, 7): (keeper, "single_digit_clean")})
                gko.enforce(T, D, {keeper: "A"})
                t = T["frames"][0]["tracks"][0]
                self.assertIsNone(D["drawn"][(5, 7)], (keeper, team))
                self.assertIsNone(shown(t), (keeper, team))

    def test_gk_only_player_kept_on_own_goalkeeper_box(self):
        T = dict(frames=[dict(win_frame=5, tracks=[named_box(7, "42", "gk")])])
        D = dict(drawn={(5, 7): ("42", "piece_confirmed")})
        gko.enforce(T, D, {"42": "A"})
        self.assertEqual(D["drawn"][(5, 7)], ("42", "piece_confirmed"))
        self.assertEqual(shown(T["frames"][0]["tracks"][0]), "42")

    def test_other_players_untouched(self):
        T = dict(frames=[dict(win_frame=5, tracks=[
            named_box(1, "31", "A"), named_box(2, "31", "B")])])
        D = dict(drawn={(5, 1): ("31", "piece_confirmed"),
                        (5, 2): ("31", "name_conserved")})
        rep = gko.enforce(T, D, {"42": "A"})
        self.assertEqual(D["drawn"][(5, 1)], ("31", "piece_confirmed"))
        self.assertEqual(D["drawn"][(5, 2)], ("31", "name_conserved"))
        self.assertEqual(shown(T["frames"][0]["tracks"][0]), "31")
        self.assertEqual(rep["drawn_removed"], 0)

    def test_every_naming_source_is_covered(self):
        sources = ["single_digit_clean", "single_digit_weighted",
                   "piece_confirmed", "name_conserved", "name_backfilled",
                   "carry_forward", "dup_box", "pan_compensated_rejoin"]
        tracks = [named_box(i, "42", "A") for i in range(len(sources))]
        T = dict(frames=[dict(win_frame=9, tracks=tracks)])
        D = dict(drawn={(9, i): ("42", s) for i, s in enumerate(sources)})
        gko.enforce(T, D, {"42": "A"})
        for i in range(len(sources)):
            self.assertIsNone(D["drawn"][(9, i)], sources[i])
            self.assertIsNone(shown(tracks[i]), sources[i])

    def test_final_stage_runs_the_guard_after_every_naming_stage(self):
        with open(os.path.join(SRC, "rules_umpire.py")) as f:
            src = f.read()
        call = "gko.enforce("
        at = src.index(call)
        for earlier in ("nc.apply_from_chain(", "rrp.rescue_and_role_prior(",
                        "dbs.suppress(", "dnt.apply(", "nlc.keep_named(",
                        "opob.resolve(", "sss.apply("):
            self.assertLess(src.index(earlier), at, earlier)
        self.assertLess(at, src.index("wg.dump_pickle(D3"))
        self.assertLess(at, src.index("tracks_local_{ua.name}.json"))


if __name__ == "__main__":
    unittest.main()
