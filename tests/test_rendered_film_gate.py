import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tools")))
import rendered_film_gate as fg
import promotion_qa_gate as pq


class KnownFailures(unittest.TestCase):
    def test_exact_list(self):
        self.assertEqual([e["id"] for e in fg.known_failures("mc")], ["ed_5245_1215", "ed_67_f2338_correct"])
        self.assertEqual(fg.known_failures("dn"), [])
        for e in fg.known_failures("mc"):
            self.assertEqual(e["tracking"], "tracked on #5 label overlap")

    def check_invalid(self, change):
        with open(fg.KNOWN_FAILURES_FILE) as f:
            d = json.load(f)
        change(d)
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "k.json")
            with open(p, "w") as f:
                json.dump(d, f)
            with self.assertRaises(ValueError):
                fg.known_failures("mc", p)

    def test_other_ids_and_thresholds_rejected(self):
        self.check_invalid(lambda d: d["known_failures"].append(
            {"game": "mc", "check": "mc_corrections", "id": "other", "tracking": "tracked on #5 label overlap"}))
        self.check_invalid(lambda d: d.update(threshold=0.5))
        self.check_invalid(lambda d: d["known_failures"][0].update(game="dn"))

    def test_promotion_requires_film_and_previous_cases(self):
        self.assertTrue(pq.evaluate_film("dn", None, {}))
        film = dict(gate="rendered_film_gate", game="dn", status="PASS", blocking_failures=[],
                    case_results=[dict(id="a", drawn="fail", rendered_names="fail")])
        self.assertTrue(pq.evaluate_film("dn", film, {"cases": ["a"]}))
        film["case_results"][0].update(drawn="pass", rendered_names="pass")
        self.assertFalse(pq.evaluate_film("dn", film, {"cases": ["a"]}))
