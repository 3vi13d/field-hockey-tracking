import contextlib
import io
import json
import os
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCORER = os.path.join(HERE, "..", "src", "score_names.py")


class LabelCorrectionsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)
        for d in ("ground_truth", "v5"):
            os.mkdir(d)
        self.base = dict(shirt_number="25", unreadable=False, team_a_outfield=True, one_person=True)
        self.labels = {
            "a": dict(self.base),
            "b": dict(self.base, shirt_number=None, unreadable=True),
            "c": dict(self.base, shirt_number="8"),
            "d": dict(self.base, one_person=False),
        }
        self.label_path = "ground_truth/eval_v6_0_segment_labels.json"
        self.write(self.label_path, dict(labels=self.labels))
        self.write("ground_truth/eval_v6_0_segments.json",
                   dict(segments=[dict(id=k, track_id=i, start=0, end=0) for i, k in enumerate(self.labels)]))
        self.write("v5/tracks_cleaned_v5.json",
                   dict(frames=[dict(win_frame=0, tracks=[dict(track_id=i, team="A") for i in range(4)])]))
        self.write("ground_truth/identity_gt.json", dict(identity=[]))
        self.drawn = {(0, 0): "15", (0, 1): ("24", "x"), (0, 2): "8", (0, 3): "15"}
        with open(self.label_path, "rb") as f:
            self.original = f.read()

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def write(self, path, value):
        with open(path, "w") as f:
            json.dump(value, f)

    def correction(self, stamp, corrections):
        path = f"ground_truth/eval_v6_0_segment_label_corrections_20261228_{stamp}.json"
        self.write(path, dict(corrections=corrections))
        return path

    def load(self):
        g = {"__name__": "sn"}
        err = io.StringIO()
        with open(SCORER) as f, contextlib.redirect_stderr(err):
            exec(compile(f.read(), SCORER, "exec"), g)
        return g, err.getvalue()

    def test_corrections_win_and_are_recorded(self):
        none, _ = self.load()
        self.assertEqual(none["score"](self.drawn)["label_correction_files"], [])
        first = self.correction("100000", {
            "a": dict(shirt_number="14", name="Player A"),
            "b": dict(shirt_number="24", name="Player B"),
        })
        second = self.correction("110000", {"a": dict(shirt_number="15", name="Player C")})
        g, err = self.load()
        before = g["score"](self.drawn, use_corrections=False)
        after = g["score"](self.drawn)
        self.assertEqual((before["precision_num"], before["precision_den"]), (1, 3))
        self.assertEqual((after["precision_num"], after["precision_den"]), (3, 4))
        self.assertEqual([w["id"] for w in after["wrong"]], ["d"])  # mixed segment rule unchanged
        self.assertEqual(after["label_correction_files"], [first, second])
        self.assertIn(first, err)
        self.assertIn(second, err)
        for mode, result in (("after", after), ("before", before)):
            rows = g["scorecard_rows"]("test", "2026-12-28", result)
            self.assertEqual(len(rows), 3)
            for row in rows:
                if mode == "after":
                    self.assertIn(first, row["basis"])
                    self.assertIn(second, row["basis"])
                else:
                    self.assertEqual(row["basis"], "ground_truth; label corrections: none")
        with open(self.label_path, "rb") as f:
            self.assertEqual(f.read(), self.original)

    def test_invalid_corrections_fail(self):
        for bad in ({}, {"missing": dict(shirt_number="1", name="Player A")},
                    {"a": dict(shirt_number=None, name="Player A")}):
            self.correction("100000", bad)
            with self.assertRaises(ValueError):
                self.load()


if __name__ == "__main__":
    unittest.main()
