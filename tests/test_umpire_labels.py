import copy
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from umpire_labels import assign_umpire_labels, check_umpire_labels


def box(tid, x, team="umpire", **kw):
    return dict(track_id=tid, team=team, conf=0.9, bbox=[x - 1, 0, x + 1, 10], **kw)


class UmpireLabelsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.h = os.path.join(self.tmp.name, "h.npz")
        np.savez(self.h, H_img_to_pitch_yd=np.repeat(np.eye(3)[None], 6, axis=0),
                 valid_mask=np.array([False, True, True, True, False, True]))

    def tearDown(self):
        self.tmp.cleanup()

    def test_new_tracks_keep_two_identities(self):
        player = box(90, 80, team="A", confirmed_jersey="14")
        T = {"frames": [
            dict(win_frame=0, tracks=[box(1, 20)]),
            dict(win_frame=1, tracks=[box(1, 20), box(2, 80), player]),
            dict(win_frame=2, tracks=[box(1, 70), box(1 + 10, 20)]),
            dict(win_frame=3, tracks=[box(3, 80)]),
            dict(win_frame=4, tracks=[box(4, 81), box(5, 30)]),
            dict(win_frame=5, tracks=[dict(box(6, 10), conf=0.0)]),
        ]}
        before = copy.deepcopy(player)
        self.assertEqual(check_umpire_labels(T)["status"], "FAIL")
        self.assertEqual(assign_umpire_labels(T, self.h), 9)
        got = [[t.get("umpire_label") for t in f["tracks"]] for f in T["frames"]]
        self.assertEqual(got, [
            ["Umpire 1"], ["Umpire 1", "Umpire 2", None], ["Umpire 1", "Umpire 1"],
            ["Umpire 2"], ["Umpire 2", "Umpire 1"], ["Umpire 1"]])
        self.assertEqual(T["frames"][1]["tracks"][2], before)
        self.assertEqual(check_umpire_labels(T)["status"], "PASS")
        saved = copy.deepcopy(T)
        self.assertEqual(assign_umpire_labels(T, self.h), 0)
        self.assertEqual(T, saved)

    def test_existing_identity_is_preserved(self):
        T = {"frames": [
            dict(win_frame=1, tracks=[box(1, 20, umpire_label="Umpire 2")]),
            dict(win_frame=2, tracks=[box(1, 20)]),
        ]}
        self.assertEqual(assign_umpire_labels(T, self.h), 1)
        self.assertEqual([f["tracks"][0]["umpire_label"] for f in T["frames"]], ["Umpire 2", "Umpire 2"])

    def test_no_valid_pitch_still_gives_two_identities(self):
        np.savez(self.h, H_img_to_pitch_yd=np.repeat(np.eye(3)[None], 1, axis=0), valid_mask=np.array([False]))
        T = {"frames": [dict(win_frame=0, tracks=[box(1, 20)])]}
        assign_umpire_labels(T, self.h)
        self.assertEqual(T["frames"][0]["tracks"][0]["umpire_label"], "Umpire 1")

    def test_qa_fails_on_any_track_id_label(self):
        for label in (None, "", "UMP #17", "Umpire 3"):
            t = box(17, 20)
            if label is not None:
                t["umpire_label"] = label
            T = {"frames": [dict(win_frame=0, tracks=[box(2, 80, umpire_label="Umpire 2"), t])]}
            self.assertEqual(check_umpire_labels(T)["status"], "FAIL", label)
        hidden = dict(box(17, 20), conf=0.0)
        self.assertEqual(check_umpire_labels({"frames": [dict(win_frame=0, tracks=[hidden])]})["status"], "FAIL")
        T = {"frames": [dict(win_frame=0, tracks=[box(17, 20, team="A")])]}
        self.assertEqual(check_umpire_labels(T)["status"], "PASS")
        self.assertEqual(check_umpire_labels(T, {"teams": [["umpire"]]})["track_id_labels"], 1)
        T["frames"][0]["tracks"][0]["roster_profile"] = {"player_name": "UMP #17"}
        self.assertEqual(check_umpire_labels(T)["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
