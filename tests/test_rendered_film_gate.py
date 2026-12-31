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
        game_a = fg.known_failures("game_a")
        self.assertEqual([e["id"] for e in game_a], ['owner_1215_5095', 'owner_double21_1143_clash', 'owner_1143_later_13'])
        self.assertTrue(all(e["tracking"] == "tracked on #23/#8; removal needs the owner's yes" for e in game_a))
        self.assertEqual(fg.known_failures("game_b"), [])
        game_b = fg.known_failures("game_b", check="umpire_identity_count")
        self.assertEqual([e["id"] for e in game_b], ["frame:9287", "frame:9288", "frame:9289", "frame:9290"])
        self.assertTrue(all(e["tracking"] == "tracked on #24 duplicate umpire box" for e in game_b))

    def check_invalid(self, change):
        with open(fg.KNOWN_FAILURES_FILE) as f:
            d = json.load(f)
        change(d)
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "k.json")
            with open(p, "w") as f:
                json.dump(d, f)
            with self.assertRaises(ValueError):
                fg.known_failures("game_a", p)

    def test_other_ids_and_thresholds_rejected(self):
        self.check_invalid(lambda d: d["known_failures"].append(
            {"game": "game_a", "check": "game_a_corrections", "id": "other", "tracking": "tracked on #5 label overlap"}))
        self.check_invalid(lambda d: d.update(threshold=0.5))
        self.check_invalid(lambda d: d["known_failures"][0].update(game="game_a"))

    def test_removing_or_editing_known_failures_needs_ed_approval(self):
        self.check_invalid(lambda d: d["known_failures"].pop())
        self.check_invalid(lambda d: d["known_failures"].pop(0))
        self.check_invalid(lambda d: d["known_failures"][-1].update(tracking="fixed"))
        self.check_invalid(lambda d: d.pop("approved_changes"))

        def change(d, **kw):
            before = d["known_failures"].pop()
            c = dict(before=before, after=None, approved_by="the owner", approved_at="2026-12-29",
                     note="the owner approved removing " + before["id"])
            c.update(kw)
            d["approved_changes"].append(c)

        self.check_invalid(lambda d: change(d, note=""))
        self.check_invalid(lambda d: change(d, approved_by="someone else"))
        self.check_invalid(lambda d: change(d, note="the owner approved removing another case"))
        with open(fg.KNOWN_FAILURES_FILE) as f:
            d = json.load(f)
        change(d)
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "k.json")
            with open(p, "w") as f:
                json.dump(d, f)
            self.assertEqual(len(fg.known_failures("game_a", p)), 2)

    def test_promotion_requires_film_and_previous_cases(self):
        self.assertTrue(pq.evaluate_film("game_b", None, {}))
        film = dict(gate="rendered_film_gate", game="game_b", status="PASS", blocking_failures=[],
                    case_results=[dict(id="a", drawn="fail", rendered_names="fail")])
        self.assertTrue(pq.evaluate_film("game_b", film, {"cases": ["a"]}))
        film["case_results"][0].update(drawn="pass", rendered_names="pass")
        with open(os.path.join(os.path.dirname(__file__), "..", "tools", "stage_cases", "game_b.json")) as f:
            film["case_results"] += [dict(id=c["id"], stage="single_digit", drawn="pass", rendered_names="not_applicable")
                                     for c in json.load(f)["cases"]]
        self.assertFalse(pq.evaluate_film("game_b", film, {"cases": ["a"]}))

    def test_only_known_unnamed_corrections_can_fail_scoring(self):
        def check(cid, unnamed):
            film = dict(gate="rendered_film_gate", game="game_a", status="PASS", blocking_failures=[],
                        game_a_corrections=dict(rows=[dict(id=cid, scoring_passed=False, unnamed_miss=unnamed)]))
            return pq.evaluate_film("game_a", film, {"corrections": [cid]})
        self.assertFalse(check("owner_1215_5095", True))
        self.assertTrue(check("owner_1215_5095", False))
        for removed in ("owner_p4_13_early", "owner_61_13", "owner_68_p20", "owner_71_named"):
            self.assertTrue(check(removed, True))
        self.assertTrue(check("owner_1168_14", True))

    def test_precision_and_coverage_floors_are_separate(self):
        floors = dict(scorer_version="v", game_b=dict(precision=None, coverage=dict(numerator=33, denominator=73)),
                      game_a=dict(precision=dict(minimum_pct=90), coverage=dict(numerator=73, denominator=127)),
                      game_a_corrections=dict(total=18, minimum_passed=13))
        good = dict(scorer_version="v", precision_num=73, precision_den=78, coverage_num=73, coverage_den=127,
                    corrections_n=18, corrections_passed=13, corrections_failed=["owner_1215_5095"])
        self.assertFalse(pq.score_floor_problems("game_a", good, floors))
        self.assertTrue(pq.score_floor_problems("game_a", dict(good, precision_num=60, precision_den=78), floors))
        self.assertTrue(pq.score_floor_problems("game_a", dict(good, coverage_num=72), floors))
        self.assertTrue(pq.score_floor_problems("game_a", dict(good, corrections_failed=["owner_1168_14"]), floors))
        self.assertTrue(pq.score_floor_problems("game_a", {}, floors))

    def test_game_b_umpire_duplicates_only_listed_frames(self):
        def check(frames, **kw):
            c = dict(status="FAIL", duplicate_label_frames=len(frames), duplicate_label_frame_ids=frames, label_switches=0)
            c.update(kw)
            return c
        ok = dict(status="PASS")
        known, bad, extra = pq.evaluate_pre_delivery("game_b", {"umpire_labels": ok, "umpire_identity_count": check([9287, 9288, 9289, 9290])}, [])
        self.assertEqual((len(known), bad, extra), (4, [], []))
        self.assertTrue(all(k["tracking"] == "tracked on #24 duplicate umpire box" for k in known))
        for game, name, c in (
            ("game_b", "umpire_identity_count", check([9287, 9291])),
            ("game_b", "umpire_identity_count", check([9286])),
            ("game_a", "umpire_identity_count", check([9287])),
            ("game_b", "duplicate_stacked_boxes", check([9287])),
            ("game_b", "umpire_identity_count", dict(status="FAIL", duplicate_label_frames=1)),
            ("game_b", "umpire_identity_count", check([9287], duplicate_label_frames=2)),
        ):
            _, bad, _ = pq.evaluate_pre_delivery(game, {"umpire_labels": ok, name: c}, [])
            self.assertEqual(bad, [name], (game, name, c))
        self.assertTrue(pq.evaluate_pre_delivery("game_b", {}, [])[2])
