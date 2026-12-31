import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import duplicate_box_suppress as dbs


def _box(tid, bb, conf=0.6, team="A", num=None):
    t = dict(track_id=tid, bbox=list(bb), conf=conf, team=team)
    if num is not None:
        t["roster_confirmed"] = True
        t["roster_profile"] = dict(jersey_number=str(num), player_name=f"P{num}", team=team)
    return t


class DuplicateBoxSuppressTest(unittest.TestCase):
    def test_suppresses_overlap_and_bridges_brief_dropout(self):
        frames = []
        drawn = {}
        # Host track 100 runs frames 0..50, drops out on 23..25
        for fi in range(51):
            ts = []
            if fi not in (23, 24, 25):
                ts.append(_box(100, [100, 100, 180, 260], conf=0.7, num="19"))
                drawn[(fi, 100)] = ("19", "piece_confirmed")
            if 20 <= fi <= 25:
                # Duplicate box 200 overlaps 100 on 20..22 and bridges 23..25
                ts.append(_box(200, [110, 102, 190, 262], conf=0.5))
            frames.append(dict(win_frame=fi, tracks=ts))
        T = dict(frames=frames)
        D = dict(drawn=drawn)
        rep = dbs.suppress(T, D)
        self.assertEqual(rep["suppressed_frames"], 3)
        self.assertEqual(rep["bridged_frames"], 3)
        by_f = {f["win_frame"]: {t["track_id"]: t for t in f["tracks"]} for f in T["frames"]}
        for fi in (20, 21, 22):
            self.assertEqual(by_f[fi][200]["conf"], 0.0)
            self.assertEqual(by_f[fi][200]["dup_box_suppressed_by"], 100)
            self.assertNotIn((fi, 200), D["drawn"])
        for fi in (23, 24, 25):
            self.assertEqual(D["drawn"][(fi, 200)], ("19", dbs.SOURCE))

    def test_does_not_suppress_named_track_or_distinct_player(self):
        frames = []
        drawn = {}
        for fi in range(40):
            ts = [_box(100, [100, 100, 180, 260], conf=0.7, num="19")]
            drawn[(fi, 100)] = ("19", "piece_confirmed")
            if 10 <= fi <= 15:
                # Distinct player far away on frames 13..15 (only briefly crosses on 10..12)
                bb = [110, 100, 190, 260] if fi <= 12 else [400, 100, 480, 260]
                ts.append(_box(201, bb, conf=0.6))
            frames.append(dict(win_frame=fi, tracks=ts))
        T = dict(frames=frames)
        D = dict(drawn=drawn)
        rep = dbs.suppress(T, D)
        self.assertEqual(rep["suppressed_frames"], 0)
        self.assertEqual(rep["bridged_frames"], 0)


if __name__ == "__main__":
    unittest.main()
