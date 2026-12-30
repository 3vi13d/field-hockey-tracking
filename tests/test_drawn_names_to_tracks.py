import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import drawn_names_to_tracks as dnt

ROSTER = {"4": ("Sadie Baker", "A"), "3": ("Laila Hochschild", "A")}


def box(tid, team="A", named=None, **kw):
    t = dict(track_id=tid, team=team, conf=0.8, bbox=[0, 0, 10, 20], roster_confirmed=named is not None)
    if named:
        t["confirmed_jersey"] = named
        t["roster_profile"] = dict(jersey_number=named, player_name=ROSTER[named][0], team="A")
    t.update(kw)
    return t


class DrawnNamesToTracks(unittest.TestCase):
    def test_conserved_name_reaches_tracks(self):
        T = dict(frames=[dict(win_frame=0, tracks=[box(7, named="4"), box(8)])])
        D = dict(drawn={(0, 7): ("4", "single_digit_clean"), (0, 8): ("4", "name_conserved")})
        rep = dnt.apply(T, D, ROSTER)
        t = T["frames"][0]["tracks"][1]
        self.assertEqual(rep["added"], 1)
        self.assertTrue(t["roster_confirmed"])
        self.assertEqual(t["roster_profile"]["player_name"], "Sadie Baker")
        self.assertEqual(t["confirmed_jersey"], "4")

    def test_existing_name_never_changed(self):
        T = dict(frames=[dict(win_frame=0, tracks=[box(7, named="3")])])
        D = dict(drawn={(0, 7): ("4", "name_conserved")})
        rep = dnt.apply(T, D, ROSTER)
        self.assertEqual(T["frames"][0]["tracks"][0]["roster_profile"]["jersey_number"], "3")
        self.assertEqual(len(rep["conflicts"]), 1)

    def test_no_name_added_off_team_a_or_without_drawn_name(self):
        T = dict(frames=[dict(win_frame=0, tracks=[box(7, team="B"), box(8), box(9, staff=True)])])
        D = dict(drawn={(0, 7): ("4", "name_conserved"), (0, 9): ("4", "name_conserved")})
        rep = dnt.apply(T, D, ROSTER)
        self.assertEqual(rep["added"], 0)
        for t in T["frames"][0]["tracks"]:
            self.assertFalse(t["roster_confirmed"])


if __name__ == "__main__":
    unittest.main()


class RosterSource(unittest.TestCase):
    def test_roster_file_is_the_source_of_names(self):
        import json, tempfile
        root = tempfile.mkdtemp()
        os.makedirs(os.path.join(root, "_pipeline"))
        with open(os.path.join(root, "_pipeline", "varsity_home_roster.json"), "w") as f:
            json.dump({"players": {"8": {"first_name": "Abigail", "last_name": "Imwalle"}}}, f)
        with open(os.path.join(root, "_pipeline", "player_profiles.json"), "w") as f:
            json.dump({"tracks": {"1": {"jersey_number": "3", "player_name": "Laila Hochschild", "team": "A"}}}, f)
        r = dnt.roster_names(root)
        self.assertEqual(r["8"][0], "Abigail Imwalle")
        self.assertEqual(r["3"][0], "Laila Hochschild")
