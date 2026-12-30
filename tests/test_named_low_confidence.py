import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import named_low_confidence as nlc


def box(tid, conf, **kw):
    t = dict(track_id=tid, bbox=[10, 10, 40, 80], conf=conf, team="A")
    t.update(kw)
    return t


def named(tid, conf, number, **kw):
    return box(tid, conf, roster_confirmed=True, confirmed_jersey=number,
               roster_profile=dict(jersey_number=number, team="A"), **kw)


class NamedLowConfidenceTest(unittest.TestCase):
    def test_restores_named_box_below_draw_cutoff(self):
        T = dict(frames=[dict(win_frame=1, tracks=[named(48, 0.18, "14")])])
        D = dict(drawn={(1, 48): ("14", "piece_confirmed")})
        rep = nlc.keep_named(T, D)
        t = T["frames"][0]["tracks"][0]
        self.assertGreaterEqual(t["conf"], 0.30)
        self.assertEqual(t["low_conf_named_from_conf"], 0.18)
        self.assertEqual(rep["restored_frames"], 1)

    def test_leaves_unnamed_low_confidence_hidden(self):
        T = dict(frames=[dict(win_frame=1, tracks=[box(9, 0.18)])])
        nlc.keep_named(T, dict(drawn={}))
        self.assertEqual(T["frames"][0]["tracks"][0]["conf"], 0.18)

    def test_leaves_suppressed_zero_confidence_hidden(self):
        T = dict(frames=[dict(win_frame=1, tracks=[named(48, 0.0, "14", dup_box_suppressed_by=803)])])
        nlc.keep_named(T, dict(drawn={(1, 48): ("14", "x")}))
        self.assertEqual(T["frames"][0]["tracks"][0]["conf"], 0.0)

    def test_does_not_repeat_a_name_already_drawn(self):
        T = dict(frames=[dict(win_frame=1, tracks=[named(803, 0.42, "14"), named(48, 0.20, "14")])])
        nlc.keep_named(T, dict(drawn={(1, 803): ("14", "x"), (1, 48): ("14", "x")}))
        ts = {t["track_id"]: t for t in T["frames"][0]["tracks"]}
        self.assertEqual(ts[48]["conf"], 0.20)
        self.assertEqual(ts[803]["conf"], 0.42)

    def test_restores_only_one_box_when_two_low_boxes_share_a_name(self):
        T = dict(frames=[dict(win_frame=1, tracks=[named(48, 0.18, "14"), named(803, 0.21, "14")])])
        nlc.keep_named(T, dict(drawn={(1, 48): ("14", "x"), (1, 803): ("14", "x")}))
        ts = {t["track_id"]: t for t in T["frames"][0]["tracks"]}
        drawn = [t for t in ts.values() if t["conf"] >= 0.30]
        self.assertEqual(len(drawn), 1)
        self.assertEqual(drawn[0]["track_id"], 803)

    def test_leaves_staff_hidden(self):
        T = dict(frames=[dict(win_frame=1, tracks=[named(48, 0.18, "14", staff=True)])])
        nlc.keep_named(T, dict(drawn={(1, 48): ("14", "x")}))
        self.assertEqual(T["frames"][0]["tracks"][0]["conf"], 0.18)


if __name__ == "__main__":
    unittest.main()
