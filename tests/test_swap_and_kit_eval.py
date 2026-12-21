import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from swap_review import analyze_swaps
from eval_kit_generalisation import evaluate_kit


class TestSwapAndKitEval(unittest.TestCase):
    def test_swap_review_categories(self):
        gt = {
            "players": [{"id": "P1", "team": "Team A", "shirt_number": "1"}],
            "frames": {
                str(k): {"k": k, "players": {"P1": {"status": "box", "bbox": [500, 300, 540, 400]}}}
                for k in range(3)
            },
        }
        # k=0 (wf=60): tid 1 (A); k=1 (wf=66): tid 2 (B) overlaps tid 1 -> cross_team_crossing
        # (and tid 1 is still on GT with IoU > 0.5 -> eval_ambig_opp_passby);
        # k=2 (wf=72): tid 1 (A) returns -> pingpong_swaps == 2
        frames = []
        for wf in range(60, 73):
            if wf == 60:
                trs = [{"track_id": 1, "conf": 0.9, "bbox": [500, 300, 540, 400], "team": "A"}]
            elif wf == 66:
                trs = [
                    {"track_id": 2, "conf": 0.9, "bbox": [500, 300, 540, 400], "team": "B", "interpolated": True},
                    {"track_id": 1, "conf": 0.9, "bbox": [510, 300, 550, 400], "team": "A"},
                ]
            elif wf == 72:
                trs = [{"track_id": 1, "conf": 0.9, "bbox": [500, 300, 540, 400], "team": "A"}]
            else:
                trs = []
            frames.append({"win_frame": wf, "tracks": trs})
        tr = {"name": "synth", "n_frames": len(frames), "frames": frames}
        with tempfile.TemporaryDirectory() as d:
            gt_p = os.path.join(d, "gt.json")
            tr_p = os.path.join(d, "tr.json")
            with open(gt_p, "w") as f:
                json.dump(gt, f)
            with open(tr_p, "w") as f:
                json.dump(tr, f)
            res = analyze_swaps(tr_p, gt_p, n_labels=3)
            self.assertEqual(res["total_swaps"], 2)
            self.assertEqual(res["counts"].get("cross_team_crossing"), 2)
            self.assertEqual(res["pingpong_swaps"], 2)
            self.assertEqual(res["eval_ambig_passby_swaps"], 1)
            self.assertEqual(res["interpolated_target_swaps"], 1)
            self.assertTrue(res["events"][0]["eval_ambig_opp_passby"])
            self.assertTrue(res["events"][0]["to_interpolated"])
            self.assertGreaterEqual(res["events"][0]["frm_iou_at_wf"], 0.5)

    def test_kit_generalisation_1fps_format(self):
        gt = {
            "frames": [
                {
                    "win_frame": 60,
                    "boxes": [
                        {"bbox": [100, 100, 140, 200], "label": "Red"},
                        {"bbox": [300, 100, 340, 200], "label": "Black"},
                        {"bbox": [500, 100, 540, 200], "label": "REF/GK"},
                    ],
                }
            ]
        }
        tr = {
            "name": "synth_kit",
            "n_frames": 61,
            "frames": [
                {
                    "win_frame": 60,
                    "tracks": [
                        {"track_id": 1, "conf": 0.9, "bbox": [100, 100, 140, 200], "team": "B"},
                        {"track_id": 2, "conf": 0.9, "bbox": [300, 100, 340, 200], "team": "A"},
                        {"track_id": 3, "conf": 0.9, "bbox": [500, 100, 540, 200], "team": "other"},
                    ],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as d:
            gt_p = os.path.join(d, "kit_gt.json")
            tr_p = os.path.join(d, "tr.json")
            with open(gt_p, "w") as f:
                json.dump(gt, f)
            with open(tr_p, "w") as f:
                json.dump(tr, f)
            res = evaluate_kit(tr_p, gt_p)
            self.assertEqual(res["matched_boxes"], 3)
            self.assertEqual(res["team_accuracy_pct"], 100.0)
            self.assertEqual(res["ref_gk_precision"], 1.0)
            self.assertEqual(res["ref_gk_recall"], 1.0)
            self.assertEqual(res["cross_team_collisions"], 0)


if __name__ == "__main__":
    unittest.main()
