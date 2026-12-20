import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from eval_tracks import evaluate


class TestPlayerRecovery(unittest.TestCase):
    def test_blinks_dropouts_and_slice(self):
        gt = {
            "players": [{"id": "P1", "team": "Team A", "shirt_number": "1"}],
            "frames": {
                str(k): {"k": k, "players": {"P1": {"status": "box", "bbox": [100, 100, 140, 200]}}}
                for k in range(5)
            },
        }
        # Frame k=2 has NO box (true dropout blink); k=3 has a low-IoU box (blink but not dropout)
        frames = []
        for f in range(60 + 6 * 5):
            tracks = []
            if f in (60, 66, 84):
                tracks = [{"track_id": 1, "conf": 0.9, "bbox": [100, 100, 140, 200]}]
            elif f == 78:  # k=3: partial overlap IoU ~ 0.25 (below 0.5, above 0.1)
                tracks = [{"track_id": 1, "conf": 0.9, "bbox": [124, 100, 164, 200]}]
            frames.append({"win_frame": f, "tracks": tracks})
        tr = {"name": "synth", "n_frames": len(frames), "frames": frames}
        with tempfile.TemporaryDirectory() as d:
            gt_p = os.path.join(d, "gt.json")
            tr_p = os.path.join(d, "tr.json")
            json.dump(gt, open(gt_p, "w"))
            json.dump(tr, open(tr_p, "w"))
            r = evaluate(tr_p, gt_p, n_labels=5)
            self.assertEqual(r["matched"], 3)
            self.assertEqual(r["blinks"], 2)
            self.assertEqual(r["dropouts"], 1)
            self.assertEqual(r["dropout_blinks"], 1)
            r_slice = evaluate(tr_p, gt_p, n_labels=5, k_lo=2, k_hi=5)
            self.assertEqual(r_slice["gt_boxes"], 3)
            self.assertEqual(r_slice["matched"], 1)


if __name__ == "__main__":
    unittest.main()
