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
        self.assertEqual(fg.known_failures("mc"), [])
        self.assertEqual(fg.known_failures("dn"), [])
        dn = fg.known_failures("dn", check="umpire_identity_count")
        self.assertEqual([e["id"] for e in dn], ["frame:9287", "frame:9288", "frame:9289", "frame:9290"])
        self.assertTrue(all(e["tracking"] == "tracked on #24 duplicate umpire box" for e in dn))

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
        self.check_invalid(lambda d: d["known_failures"][0].update(game="mc"))

    def test_promotion_requires_film_and_previous_cases(self):
        self.assertTrue(pq.evaluate_film("dn", None, {}))
        film = dict(gate="rendered_film_gate", game="dn", status="PASS", blocking_failures=[],
                    case_results=[dict(id="a", drawn="fail", rendered_names="fail")])
        self.assertTrue(pq.evaluate_film("dn", film, {"cases": ["a"]}))
        film["case_results"][0].update(drawn="pass", rendered_names="pass")
        self.assertFalse(pq.evaluate_film("dn", film, {"cases": ["a"]}))

    def test_dn_umpire_duplicates_only_listed_frames(self):
        def check(frames, **kw):
            c = dict(status="FAIL", duplicate_label_frames=len(frames), duplicate_label_frame_ids=frames, label_switches=0)
            c.update(kw)
            return c
        ok = dict(status="PASS")
        known, bad, extra = pq.evaluate_pre_delivery("dn", {"umpire_labels": ok, "umpire_identity_count": check([9287, 9288, 9289, 9290])}, [])
        self.assertEqual((len(known), bad, extra), (4, [], []))
        self.assertTrue(all(k["tracking"] == "tracked on #24 duplicate umpire box" for k in known))
        for game, name, c in (
            ("dn", "umpire_identity_count", check([9287, 9291])),
            ("dn", "umpire_identity_count", check([9286])),
            ("mc", "umpire_identity_count", check([9287])),
            ("dn", "duplicate_stacked_boxes", check([9287])),
            ("dn", "umpire_identity_count", dict(status="FAIL", duplicate_label_frames=1)),
            ("dn", "umpire_identity_count", check([9287], duplicate_label_frames=2)),
        ):
            _, bad, _ = pq.evaluate_pre_delivery(game, {"umpire_labels": ok, name: c}, [])
            self.assertEqual(bad, [name], (game, name, c))
        self.assertTrue(pq.evaluate_pre_delivery("dn", {}, [])[2])
