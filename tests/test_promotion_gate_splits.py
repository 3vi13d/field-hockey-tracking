import importlib.util
import json
import os
import pickle
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PromotionGateSplits(unittest.TestCase):
    def test_game_b_gate_applies_corrections_and_split_subspans(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            bundle = tmp / "gate"
            root = tmp / "game_b"
            bundle.mkdir()
            (root / "ground_truth").mkdir(parents=True)
            (root / "v5").mkdir()
            (root / "v6_14_camera_pan" / "heldout_scoring").mkdir(parents=True)
            shutil.copy2(ROOT / "tools" / "promotion_qa_gate.py", bundle / "promotion_qa_gate.py")
            shutil.copy2(ROOT / "patches" / "score_names_game_b_v2.py", bundle / "score_names_game_b_v2.py")

            def dump(path, value):
                path.write_text(json.dumps(value))

            mixed = dict(shirt_number=None, unreadable=True, team_a_outfield=True, one_person=False)
            dump(root / "ground_truth" / "eval_v6_0_segment_labels.json", dict(labels={
                "a": dict(mixed, shirt_number="7", unreadable=False, one_person=True),
                "b": mixed,
            }))
            dump(root / "ground_truth" / "eval_v6_0_segments.json", dict(segments=[
                dict(id="a", track_id=1, start=0, end=0),
                dict(id="b", track_id=2, start=0, end=3),
            ]))
            dump(root / "ground_truth" / "identity_gt.json", dict(identity=[]))
            dump(root / "v5" / "tracks_cleaned_v5.json", dict(frames=[
                dict(win_frame=f, tracks=[dict(track_id=t, team="A", conf=0.9) for t in (1, 2)])
                for f in range(4)
            ]))
            extra = tmp / "labels.json"
            dump(extra, dict(
                corrections=dict(a=dict(shirt_number="8", name="Player A")),
                segment_splits=dict(b=dict(track_id=2, start=0, end=3, subsegments=[
                    dict(id="b_a", start=0, end=1, shirt_number="2", name="Player B",
                         unreadable=False, team_a_outfield=True, one_person=True),
                    dict(id="b_b", start=2, end=3, shirt_number=None, name="other",
                         unreadable=True, team_a_outfield=False, one_person=False),
                ])),
            ))
            drawn = tmp / "drawn.pkl"
            spec = importlib.util.spec_from_file_location("promotion_gate_splits", bundle / "promotion_qa_gate.py")
            gate = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(gate)

            def run(labels):
                drawn.write_bytes(pickle.dumps({k: (v, "test") for k, v in labels.items()}))
                return gate.score_inputs("game_b", {}, str(root), str(drawn), tmp,
                                         dict(game_b_label_correction=str(extra)))

            good = run({(0, 1): "8", (0, 2): "2", (1, 2): "2"})
            self.assertEqual((good["precision_num"], good["precision_den"]), (2, 2))
            self.assertEqual((good["coverage_num"], good["coverage_den"]), (2, 2))
            self.assertEqual(good["wrong"], [])

            bad = run({(0, 1): "8", (0, 2): "2", (1, 2): "2", (2, 2): "2", (3, 2): "2"})
            self.assertEqual([(w["id"], w["kind"]) for w in bad["wrong"]], [("b_b", "mixed")])

            missing = run({(0, 1): "8"})
            self.assertEqual([m["id"] for m in missing["misses"]], ["b_a"])


if __name__ == "__main__":
    unittest.main()
