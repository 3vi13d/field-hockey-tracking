import json, os, subprocess, sys, tempfile, unittest
import numpy as np

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, SRC)

from adaptive_kit_v3 import is_edge_sliver
from ball_physics_filter import filter_speed_and_relock

W = 1920


class TestEdgeSliver(unittest.TestCase):
    def test_left_edge_thin_sliver(self):
        # Clip 1 style: partial player cut by the left edge, width/height about 0.17.
        boxes = [[0, 440, 11 + (i % 3) * 5, 589] for i in range(39)]
        self.assertTrue(is_edge_sliver(boxes, W))

    def test_right_edge_thin_sliver(self):
        boxes = [[W - 20, 400, W, 560] for _ in range(20)]
        self.assertTrue(is_edge_sliver(boxes, W))

    def test_edge_but_full_width_person_not_sliver(self):
        # Genuine official/goalkeeper partly near the edge but with a normal width/height ratio.
        boxes = [[0, 400, 80, 560] for _ in range(30)]
        self.assertFalse(is_edge_sliver(boxes, W))

    def test_thin_but_not_edge_clipped(self):
        boxes = [[600, 400, 620, 560] for _ in range(30)]
        self.assertFalse(is_edge_sliver(boxes, W))

    def test_edge_share_below_threshold(self):
        boxes = [[0, 400, 20, 560] for _ in range(8)] + [[600, 400, 620, 560] for _ in range(2)]
        self.assertFalse(is_edge_sliver(boxes, W))

    def test_empty(self):
        self.assertFalse(is_edge_sliver([], W))


class TestDistantRelock(unittest.TestCase):
    def _clip3_like(self):
        t = {f: None for f in range(30)}
        for i, f in enumerate(range(6)):
            t[f] = (900.0 + 6 * i, 628.0)
        # Gap of 10 frames, then a real pass continuing far from the old position.
        t[16] = (1134.0, 581.0)
        t[17] = (1140.0, 588.0)
        t[18] = (1146.0, 595.0)
        return t

    def test_distant_relock_keeps_continuation_of_new_path(self):
        t = self._clip3_like()
        out, removed = filter_speed_and_relock(t)
        self.assertEqual(removed, [])
        for f in (16, 17, 18):
            self.assertIsNotNone(out[f])

    def test_distant_relock_drops_bounce_when_old_path_resumes(self):
        t = self._clip3_like()
        # The later detections return close to the old position, so frame 16 is a false excursion.
        t[17] = (905.0, 630.0)
        t[18] = (908.0, 630.0)
        out, removed = filter_speed_and_relock(t)
        self.assertEqual(removed, [16])
        self.assertIsNone(out[16])
        self.assertIsNotNone(out[17])

    def test_impossible_speed_jump_still_removed(self):
        t = {f: None for f in range(10)}
        t[0] = (100.0, 100.0)
        t[1] = (102.0, 100.0)
        t[2] = (400.0, 100.0)
        t[3] = (104.0, 100.0)
        t[4] = (106.0, 100.0)
        out, removed = filter_speed_and_relock(t)
        self.assertEqual(removed, [2])
        self.assertIsNone(out[2])
        self.assertEqual(out[3], (104.0, 100.0))


def _write_synth(d):
    import cv2
    W_, H_, N = 640, 360, 30
    vw = cv2.VideoWriter(os.path.join(d, "syn.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W_, H_))
    for _ in range(N):
        f = np.zeros((H_, W_, 3), np.uint8)
        f[:] = (40, 150, 40)            # green turf
        f[100:200, 300:340] = (30, 30, 200)  # player
        f[5:60, 500:530] = (120, 120, 120)   # off-pitch equipment
        vw.write(f)
    vw.release()
    frames = []
    for i in range(N):
        frames.append(dict(win_frame=i, tracks=[
            dict(track_id=1, conf=0.90, bbox=[300, 100, 340, 200], turf=1.0),  # real player
            dict(track_id=2, conf=0.23, bbox=[500, 5, 530, 60], turf=0.20),    # low-turf, low-conf equipment
            dict(track_id=3, conf=0.70, bbox=[100, 5, 140, 60], turf=0.20),    # low-turf but confident (far player)
            dict(track_id=4, conf=0.19, bbox=[200, 250, 240, 330], turf=0.90),  # empty grass, low conf
        ]))
    json.dump(dict(frames=frames), open(os.path.join(d, "inp.json"), "w"))
    json.dump(dict(teams=[["A", "A", "B", "A"] for _ in range(N)]), open(os.path.join(d, "teams.json"), "w"))


def _run_stitch(d, extra):
    out = os.path.join(d, "out.json")
    n = 1
    while os.path.exists(out):
        n += 1
        out = os.path.join(d, f"out_{n}.json")
    subprocess.run(
        [sys.executable, os.path.join(SRC, "stitch_tracks.py"), "--inp", os.path.join(d, "inp.json"),
         "--team_json", os.path.join(d, "teams.json"), "--out", out, "--video", os.path.join(d, "syn.mp4")] + extra,
        check=True, capture_output=True,
    )
    return json.load(open(out))


class TestPostStitchDrops(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _write_synth(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_defaults(self):
        d = _run_stitch(self.tmp.name, [])
        self.assertEqual(d["params"]["drop_low_turf_conf"], 0.35)
        self.assertEqual(d["params"]["drop_low_turf_hi"], 0.35)
        self.assertEqual(d["params"]["drop_empty_grass"], 0.22)
        self.assertEqual(d["low_turf_conf_output_ids"], [2])
        self.assertEqual(d["empty_grass_output_ids"], [4])
        ids = {t["track_id"] for f in d["frames"] for t in f["tracks"]}
        self.assertEqual(ids, {1, 3})

    def test_disabled_keeps_all(self):
        d = _run_stitch(self.tmp.name, ["--drop_low_turf_conf", "0", "--drop_empty_grass", "0"])
        ids = {t["track_id"] for f in d["frames"] for t in f["tracks"]}
        self.assertEqual(ids, {1, 2, 3, 4})


if __name__ == "__main__":
    unittest.main()
