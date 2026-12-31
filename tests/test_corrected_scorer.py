import ast
import os
import unittest
import math
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load(name, cases, segments=None):
    path = os.path.join(ROOT, "patches", name)
    with open(path) as f:
        tree = ast.parse(f.read())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
            {"score_corrections", "drawn_label", "unnamed_label", "score", "kind", "wilson"}]
    env = dict(GT={"identity": cases}, IDX={}, Counter=Counter, math=math,
               SEGS=segments or [], LAB={s["id"]: dict(one_person=True, team_a_outfield=True,
                    shirt_number="4", unreadable=False) for s in (segments or [])},
               segment_name=lambda drawn, s: (drawn.get(s["id"]), "", {}),
               LABEL_CORRECTION_FILES=[])
    env.update(LAB=env["LAB"], ORIGINAL_LAB=env["LAB"], ORIGINAL_SEGS=env["SEGS"])
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), env)
    return env


class CorrectedScorer(unittest.TestCase):
    def test_positive_unnamed_is_miss_and_negative_cases_are_unchanged(self):
        positives = [
            dict(id="bare", source="owner_correction", track_id=61, frames=[1], truth_number="4"),
            dict(id="noted", source="owner_correction", track_id=61, frames=[1], truth_number="4", drawn_label_noted="21"),
            dict(id="correct", case_type="correct_name", track_id=61, frames=[1], truth_number="4"),
        ]
        negatives = [
            dict(id="negative", source="owner_correction", track_id=61, frames=[1], truth_number="4", truth_not_number="21"),
            dict(id="wrong_name", case_type="wrong_name_regression", track_id=61, frames=[1], truth_number="4", drawn_label_noted="21"),
        ]
        for name in ("score_names_game_a.py", "score_names_game_b_v2.py"):
            with self.subTest(scorer=name):
                env = load(name, positives + negatives,
                           [dict(id="a", track_id=1, start=1, end=1), dict(id="b", track_id=2, start=1, end=1)])
                for label, positive_pass in ((None, False), (("#61 A", "bare"), False), (("4", "ok"), True)):
                    drawn = {(1, 61): label}
                    got = [r["passed"] for r in env["score_corrections"](drawn)]
                    self.assertEqual(got, [positive_pass] * 3 + [True, True])
                got = [r["passed"] for r in env["score_corrections"]({(1, 61): ("21", "ok")})]
                self.assertEqual(got[3:], [False, False])
                s = env["score"]({"a": "4"})
                self.assertEqual((s["precision_num"], s["precision_den"], s["misses_n"], len(s["wrong"])), (1, 1, 1, 0))
                self.assertEqual((s["coverage_num"], s["coverage_den"]), (1, 2))
                s = env["score"]({"a": "4", "b": "5"})
                self.assertEqual((s["precision_num"], s["precision_den"], s["coverage_num"], s["coverage_den"]), (1, 2, 1, 2))

    def test_identity_correction_ed_5245_p13(self):
        import json, tempfile
        path = os.path.join(ROOT, "patches", "score_names_game_a.py")
        with open(path) as f:
            tree = ast.parse(f.read())
        keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
                {"apply_identity_corrections", "score_corrections", "drawn_label", "unnamed_label"}]
        gt = {"identity": [dict(id="owner_5245_1215", source="owner_correction", track_id=1215,
                                frames=[5245], truth_number="4", drawn_label_noted="21")]}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"corrections": {"owner_5245_1215": {"truth_number": "13", "truth_name": "#13", "case_type": "correct_name"}}}, tf)
            cp = tf.name
        try:
            env = dict(json=json, Counter=Counter)
            exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), env)
            env["GT"] = env["apply_identity_corrections"](gt, [cp])
            self.assertTrue(env["score_corrections"]({(5245, 1215): ("13", "ok")})[0]["passed"])
            self.assertFalse(env["score_corrections"]({(5245, 1215): ("4", "ok")})[0]["passed"])
            self.assertFalse(env["score_corrections"]({(5245, 1215): None})[0]["passed"])
        finally:
            os.unlink(cp)
