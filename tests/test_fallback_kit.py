
import ast
import os
import sys
import unittest
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import single_digit_width as w

# Shirt, shorts, socks in Lab. No colour is encoded in the implementation.
HOME = [130, 10, -22, 132, 8, -3, 128, 8, -20]
AWAY = [225, 2, 4, 150, 4, 8, 155, 21, 8]


def darken(x, factor):
    y = list(map(float, x))
    for j in (0, 3, 6):
        y[j] *= factor
    for j in (1, 2, 4, 5, 7, 8):
        y[j] *= factor
    return y


def read(frame, digit):
    return dict(frame=frame, digit=str(digit), cf=0.98,
                geom=dict(width_ratio=.31, aspect=.7, rel_cx=.5, box_w=30, box_h=100))


class FallbackKitAndVisibilityTests(unittest.TestCase):
    def run_stage(self, player_kit, *, original=False, low=(), frame_teams=None,
                  home=HOME, away=AWAY):
        path = os.path.join(ROOT, "src", "apply_dup3sd_b.py")
        with open(path) as f:
            tree = ast.parse(f.read())
        nodes = []
        started = False
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "digit_log" for t in n.targets):
                started = True
            if started:
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "reads" for t in n.targets):
                    break
                nodes.append(n)
        self.assertTrue(nodes)

        frames = list(range(100, 131))
        rows, team, conf, drawn = [], {}, {}, {}
        for i in range(20):
            for tid, colour, labteam in ((10, home, "A"), (11, away, "B")):
                key = (i, tid)
                rows.append([i, tid, 0, 0] + list(colour))
                team[key] = labteam
                conf[key] = .9
                if labteam == "A":
                    drawn[key] = ("8", "piece_confirmed")
        for fi in frames:
            key = (fi, 1)
            rows.append([fi, 1, 0, 0] + list(player_kit))
            team[key] = (frame_teams or {}).get(fi, "A")
            conf[key] = .1 if fi in low else .9
        R = np.asarray(rows, float)
        rs = [read(100, 4), read(115, 4), read(130, 4)]
        if original:
            rs = [read(100, 4), read(102, 4)]
            for r in rs:
                r["geom"]["width_ratio"] = .15

        for r in rs:
            r["tid"] = 1
            g = r["geom"]
            g.pop("box_w", None)
            g.pop("box_h", None)

        def visible(fi, tid):
            return conf.get((fi, tid), 0) >= .30 and team.get((fi, tid)) != "staff"

        ns = {name: getattr(w, name) for name in dir(w) if not name.startswith("__")}
        # The module import itself may be used by the script.
        ns.update(single_digit_width=w, np=np, Counter=Counter, defaultdict=defaultdict,
                  os=os, sys=sys, warnings=__import__("warnings"),
                  D=dict(pieces={0: dict(tid=1, start=100, end=130, frames=frames)}),
                  base=dict(drawn), drawn=drawn, R=R, pr={0: [i for i, r in enumerate(rows) if r[1] == 1]},
                  team=team, conf=conf, suppressed=set(), visible=visible,
                  by_piece={0: rs}, boxes={(r['frame'], 1): [0, 0, 30, 100] for r in rs}, track_reads=defaultdict(list),
                  kit={0: ("A", "A")}, byf=defaultdict(set),
                  lab=lambda v: None if v is None else str(v[0] if isinstance(v, tuple) else v))
        # Include imports and helper definitions that precede the naming loop.
        helpers = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
                   and not (isinstance(n, ast.ImportFrom) and n.module not in
                            ("single_digit_width", "collections", "__future__"))
                   and not (isinstance(n, ast.Import) and any(a.name not in ("warnings", "numpy") for a in n.names))]
        helpers += [n for n in tree.body if isinstance(n, (ast.FunctionDef,)) and
                    n.name not in ("visible",)]
        mod = ast.Module(body=helpers + nodes, type_ignores=[])
        exec(compile(mod, path, "exec"), ns)
        return {fi: ns["drawn"].get((fi, 1)) for fi in frames if ns["drawn"].get((fi, 1)) is not None}

    def test_shadowed_opposition_kit_is_rejected(self):
        self.assertEqual(self.run_stage(darken(AWAY, .52)), {})

    def test_matching_home_kit_is_kept_in_shadow(self):
        self.assertEqual(len(self.run_stage(HOME)), 31)
        self.assertEqual(len(self.run_stage(darken(HOME, .7))), 31)

    def test_constraint_is_learned_from_each_games_kits(self):
        # Reverse the fixture's kits: the same appearance now belongs to the other team.
        self.assertEqual(len(self.run_stage(AWAY, home=AWAY, away=HOME)), 31)
        self.assertEqual(self.run_stage(HOME, home=AWAY, away=HOME), {})

    def test_similar_contrast_between_teams_does_not_reject_home(self):
        away = [225, 10, -22, 227, 8, -3, 223, 8, -20]
        self.assertEqual(len(self.run_stage(HOME, away=away)), 31)

    def test_low_confidence_and_non_home_frames_are_skipped(self):
        got = self.run_stage(HOME, low=(129, 130), frame_teams={110: "B", 111: "staff"})
        self.assertEqual(sorted(got), [f for f in range(100, 129) if f not in (110, 111)])

    def test_original_single_digit_path_is_unchanged(self):
        got = self.run_stage(darken(AWAY, .52), original=True, low=(130,))
        self.assertEqual(len(got), 31)


if __name__ == "__main__":
    unittest.main()
