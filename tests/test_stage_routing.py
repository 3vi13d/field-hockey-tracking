import importlib.util
import json
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeEvaluator:
    def index_tracks(self, tracks):
        return tracks

    def score_cases(self, cases, drawn, idx, pitch=None):
        return [dict(id=c["id"], status="pass" if drawn.get("value") == c["want"] and idx == c["tracks"] else "fail")
                for c in cases["cases"] if c.get("status") != "superseded"]


class StageRoutingTests(unittest.TestCase):
    def setUp(self):
        self.sr = load(ROOT / "tools/stage_routing.py", "stage_routing")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "run"
        (self.run / "umpire").mkdir(parents=True)
        (self.root / "v5").mkdir()
        (self.root / "v5/tracks_cleaned_v5.json").write_text(json.dumps("source"))
        self.final = self.run / "umpire/game_b_umpire_drawn.pkl"
        self.stage = self.run / "dup3sd_b_game_b.pkl"
        self.write_stage("4")
        self.cases = dict(cases=[
            dict(id="middle", stage="single_digit", want="4", tracks="source"),
            dict(id="final", want="4", tracks="final"),
        ])

    def write_stage(self, value):
        with open(self.stage, "wb") as f:
            pickle.dump(dict(drawn=dict(value=value)), f)

    def score(self):
        return self.sr.score_routed(FakeEvaluator(), self.cases, dict(value="4"), "final",
                                    self.final, self.root)

    def test_each_case_uses_its_own_stage(self):
        rows, inputs = self.score()
        self.assertEqual([(r["id"], r["status"]) for r in rows], [("middle", "pass"), ("final", "pass")])
        self.assertEqual(inputs["drawn"], str(self.stage))

    def test_final_name_does_not_hide_single_digit_failure(self):
        self.write_stage(None)
        rows, _ = self.score()
        self.assertEqual([r["status"] for r in rows], ["fail", "pass"])

    def test_missing_single_digit_output_fails(self):
        self.stage.unlink()
        with self.assertRaises(FileNotFoundError):
            self.score()

    def test_unknown_stage_fails(self):
        self.cases["cases"][0]["stage"] = "unknown"
        with self.assertRaises(ValueError):
            self.score()

    def test_promotion_requires_single_digit_results(self):
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            pq = load(ROOT / "tools/promotion_qa_gate.py", "pq_stage_test")
            required = json.loads((ROOT / "tools/stage_cases/game_b.json").read_text())["cases"]
            self.assertTrue(required)
            film = dict(gate="rendered_film_gate", game="game_b", status="PASS", blocking_failures=[], case_results=[])
            self.assertTrue(pq.evaluate_film("game_b", film, {}))
            film["case_results"] = [dict(id=c["id"], stage="single_digit", drawn="pass",
                                         rendered_names="not_applicable") for c in required]
            self.assertEqual(pq.evaluate_film("game_b", film, {}), [])
            film["case_results"][0]["stage"] = "final"
            self.assertTrue(pq.evaluate_film("game_b", film, {}))
        finally:
            sys.path.remove(str(ROOT / "tools"))


if __name__ == "__main__":
    unittest.main()
