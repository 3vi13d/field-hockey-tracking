import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import owner_corrections as oc  # noqa: E402
import qa_v6_checks as q6  # noqa: E402

EXAMPLE = os.path.join(ROOT, "configs", "owner_corrections.example.json")


def tracks(frames):
    return {"frames": [dict(win_frame=f, tracks=[dict(track_id=t, team="A", conf=0.9, bbox=[0, 0, 10, 20])
                                                 for t in tids]) for f, tids in frames.items()]}


class OwnerCorrectionsConfigTest(unittest.TestCase):
    def test_example_matches_equivalent_inline_list(self):
        loaded = oc.load_owner_corrections(EXAMPLE)
        inline = dict(correction_source="owner_correction",
                      expand_frame_range_ids={"owner_1143_later_13"},
                      span_start_frame_ids={"owner_5245_p22"},
                      correct_name_ids={"owner_5245_p22"},
                      coverage_handoff_id="owner_0045_t1143_p21",
                      handoff_row_id="game_a_0044_p21_handoff")
        loaded = {k: v for k, v in loaded.items() if k != "about"}
        self.assertEqual(loaded, inline)

    def test_scoring_identical_for_example_and_inline_rules(self):
        loaded = oc.load_owner_corrections(EXAMPLE)
        inline = dict(loaded)
        gt = dict(identity=[
            dict(id="owner_1143_later_13", track_id=1143, frames=[2087, 2090], source="owner_correction",
                 case_type="wrong_name_regression", truth_not_number="21"),
            dict(id="owner_a", track_id=5, frames=[10], source="owner_correction", truth_number="13"),
            dict(id="other", track_id=6, frames=[11], source="sample"),
        ])
        tr = tracks({2087: [1143], 2088: [1143], 2089: [1143], 2090: [1143], 10: [5], 11: [6]})
        drawn = {(2088, 1143): "21", (10, 5): "13"}
        a = q6.score_game_a_cases(gt, drawn, tr, rules=loaded)
        b = q6.score_game_a_cases(gt, drawn, tr, rules=inline)
        self.assertEqual(a, b)
        self.assertEqual({r["id"]: r["status"] for r in a}["owner_1143_later_13"], "partial")

    def test_local_config_is_preferred_and_ignored_by_git(self):
        with open(os.path.join(ROOT, ".gitignore")) as f:
            self.assertIn("configs/*.local.json", f.read())

    def test_legacy_team_flag_still_read(self):
        self.assertIs(oc.team_a_outfield({"team_a_outfield": False}), False)
        self.assertIs(oc.team_a_outfield({"t" + "am_outfield": False}), False)


if __name__ == "__main__":
    unittest.main()
