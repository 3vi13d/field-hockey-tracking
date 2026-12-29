import json
import subprocess
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import seeded_team_assignment as model


def kit(name):
    return np.tile(model.colour_lab(name), (3, 1))


class TestSeededTeamAssignment(unittest.TestCase):
    def setUp(self):
        self.fps = 10.0
        self.rows = []
        self.tracks = {}
        self.teams = []
        colours = {"red": kit("red"), "white": kit("white")}
        self.teams = [0, 0, 1, 1]
        for f in range(160):
            for tid, team in enumerate(self.teams):
                x = (20.0 if team == 0 else 80.0) if f < 30 else (80.0 if team == 0 else 20.0)
                self.tracks[f, tid] = dict(bbox=[x - 1, 0, x + 1, 10])
                self.rows.append(colours["red" if team == 0 else "white"])
        self.X = np.array(self.rows)
        self.fi = np.array([f for f in range(160) for _ in range(4)])
        self.tids = np.array([t for _ in range(160) for t in range(4)])
        identity = np.eye(3)
        identity[1, 1] = 0
        identity[1, 2] = 10
        self.H = np.tile(identity, (160, 1, 1))
        self.valid = np.ones(160, bool)

    def seed(self):
        return model.seed(self.X, self.fi, self.tids, self.tracks, self.H, self.valid, self.fps)

    def test_opening_uses_halves_and_known_colour(self):
        C, report = self.seed()
        self.assertEqual(report["players"], [2, 2])
        self.assertEqual(model.choose_home(C, "white")[0], 1)
        self.assertEqual(model.choose_home(C[::-1], "red")[0], 1)
        self.assertEqual(model.choose_home(C, None)[1]["method"], "existing darker-shirt cluster")

    def test_missing_or_indistinct_opening_is_unusable(self):
        C, report = model.seed(self.X, self.fi + 100, self.tids, self.tracks, self.H, self.valid, self.fps)
        self.assertIsNone(C)
        self.assertIn("reason", report)
        same = np.tile(kit("white"), (len(self.X), 1, 1))
        C, report = model.seed(same, self.fi, self.tids, self.tracks, self.H, self.valid, self.fps)
        self.assertIsNone(C)

    def make_root(self, root, missing_opening=False):
        gate = os.path.join(root, "offline")
        for d in [gate, os.path.join(root, "_pipeline"), os.path.join(root, "v5")]:
            os.makedirs(d)
        R = np.full((len(self.X), 13), np.nan)
        R[:, 0] = self.fi
        R[:, 1] = self.tids
        R[:, 4:13] = self.X.reshape(-1, 9)
        if missing_opening:
            R = R[R[:, 0] >= 30]
        np.savez(os.path.join(gate, "clip_bands.npz"), rows=R)
        valid = self.valid.copy()
        np.savez(os.path.join(root, "_pipeline/pitch_H.npz"), H_img_to_pitch_yd=self.H, valid_mask=valid, fps=self.fps)
        frames = [dict(win_frame=f, tracks=[dict(track_id=t, team="A", **self.tracks[f, t]) for t in range(4)])
                  for f in range(160)]
        with open(os.path.join(root, "v5/tracks_cleaned_v5.json"), "w") as f:
            json.dump(dict(frames=frames), f)
        with open(os.path.join(root, "_pipeline/home_roster.json"), "w") as f:
            json.dump(dict(kit_color="white"), f)
        return gate

    def test_teams_swapping_sides_keep_their_kits(self):
        with tempfile.TemporaryDirectory() as root:
            out = model.build(root, self.make_root(root))
        self.assertIsNone(out["report"]["fallback"])
        self.assertEqual([a["team"] for a in out["assignments"]], ["B", "B", "A", "A"])
        self.assertGreater(len(out["windows"]), 1)

    def test_cut_off_opening_falls_back(self):
        with tempfile.TemporaryDirectory() as root:
            gate = self.make_root(root, missing_opening=True)
            out = model.build(root, gate)
            self.assertEqual(out["report"]["fallback"], "whole-game clustering")
            self.assertEqual([a["team"] for a in out["assignments"]], ["B", "B", "A", "A"])

            p = os.path.join(gate, "clip_bands.npz")
            with np.load(p) as z:
                R = z["rows"][:2].copy()
            np.savez(p, rows=R)
            part = lambda j: dict(mu=[0, 0, 0], sd=[1, 1, 1],
                                  centres=[kit("white")[j].tolist(), kit("red")[j].tolist()], team=["A", "B"])
            with open(os.path.join(gate, "clip_cluster_model.json"), "w") as f:
                json.dump(dict(shirt=part(0), sock=part(2)), f)
            out = model.build(root, gate)
            self.assertEqual(out["report"]["fallback"], "v6.16d offline clusters")

    def test_changed_team_removes_name_and_preserves_officials(self):
        tracks = dict(frames=[dict(win_frame=0, tracks=[
            dict(track_id=1, team="A", roster_confirmed=True, confirmed_jersey="3",
                 roster_profile=dict(team="A", player_name="Player One")),
            dict(track_id=2, team="umpire"),
        ])])
        report, _ = model.apply_teams(tracks, [
            dict(tid=1, frames=[0], team="B"), dict(tid=2, frames=[0], team="B")])
        a, b = tracks["frames"][0]["tracks"]
        self.assertEqual(a["team"], "B")
        self.assertFalse(a["roster_confirmed"])
        self.assertNotIn("roster_profile", a)
        self.assertEqual(b["team"], "umpire")
        self.assertEqual(report["removed_named_boxes"], 1)

    def test_local_kit_prior_overrides_roster(self):
        with tempfile.TemporaryDirectory() as root:
            gate = self.make_root(root)
            priors = os.path.join(root, "priors.json")
            with open(priors, "w") as f:
                json.dump(dict(games=dict(clip=dict(kit_color="red"))), f)
            os.environ["FHT_KIT_PRIORS"] = priors
            try:
                out = model.build(root, gate)
            finally:
                del os.environ["FHT_KIT_PRIORS"]
        self.assertEqual(out["report"]["home_reason"]["method"], "kit priors kit_color")
        self.assertEqual([a["team"] for a in out["assignments"]], ["A", "A", "B", "B"])

    def test_example_kit_priors_are_valid_colours(self):
        with open(os.path.join(model.CONFIG_DIR, "kit_priors.example.json")) as f:
            games = json.load(f)["games"]
        for g in games.values():
            self.assertIsNotNone(model.colour_lab(g["kit_color"]))

    def test_command_writes_to_new_run_folder(self):
        with tempfile.TemporaryDirectory() as root:
            gate = self.make_root(root)
            p = subprocess.run([sys.executable, "-B", model.__file__, root, gate],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            d = p.stdout.strip().splitlines()[-1]
            self.assertTrue(os.path.isfile(os.path.join(d, "team_model.json")))


if __name__ == "__main__":
    unittest.main()
