import os
import sys
import unittest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from carry_over import carry_over_names, reads_consistent
from split_tracks import split_and_name


def _box(x, y, w=40, h=90):
    return [x, y, x + w, y + h]


def _tracks_two_pieces():
    frames = []
    reads = {}
    for fi in range(0, 25):
        frames.append({
            "win_frame": fi,
            "tracks": [{"track_id": 1, "bbox": _box(300, 400), "conf": 0.9, "team": "A"}],
        })
        reads[f"{fi}:1"] = {"reads": [["19", 0.95]]}
    for fi in range(30, 50):
        frames.append({
            "win_frame": fi,
            "tracks": [{"track_id": 2, "bbox": _box(304, 402), "conf": 0.9, "team": "A"}],
        })
        reads[f"{fi}:2"] = {"reads": []}
    return {"frames": frames}, reads


class TestCarryOver(unittest.TestCase):
    def test_partial_digit_only_narrows_two_digit_candidate(self):
        self.assertFalse(reads_consistent({}, {"4": 3}, "14"))
        self.assertTrue(reads_consistent({"14": 2}, {"4": 3}, "14"))
        self.assertFalse(reads_consistent({"11": 3}, {}, "14"))
        self.assertFalse(reads_consistent({}, {"7": 2}, "14"))

    def test_forward_handoff_carries_name(self):
        tracks, reads_json = _tracks_two_pieces()
        split = split_and_name(tracks, reads_json, roster={"19": "player_01"}, team="A")
        self.assertTrue(any(v == "19" for v in split["names"].values()), split["names"])
        pitch = {}
        for f in tracks["frames"]:
            fi = f["win_frame"]
            for t in f["tracks"]:
                pitch[(fi, t["track_id"])] = (20.0, 15.0)
        parsed = split["reads"]
        drawn, applied, log = carry_over_names(
            split["pieces"], split["drawn"], split["split_log"], tracks, parsed,
            roster={"19": "player_01"}, pitch_at=pitch,
        )
        self.assertTrue(applied, log)
        carried = [v for (fi, tid), v in drawn.items() if tid == 2]
        self.assertTrue(carried)
        self.assertTrue(all(v[0] == "19" for v in carried))

    def test_once_per_frame_blocks_carry_onto_occupied_number(self):
        frames = []
        reads = {}
        for fi in range(0, 25):
            frames.append({
                "win_frame": fi,
                "tracks": [
                    {"track_id": 1, "bbox": _box(300, 400), "conf": 0.9, "team": "A"},
                    {"track_id": 3, "bbox": _box(700, 410), "conf": 0.9, "team": "A"},
                ],
            })
            reads[f"{fi}:1"] = {"reads": [["19", 0.95]]}
            reads[f"{fi}:3"] = {"reads": [["19", 0.95]]}
        for fi in range(30, 50):
            frames.append({
                "win_frame": fi,
                "tracks": [
                    {"track_id": 2, "bbox": _box(304, 402), "conf": 0.9, "team": "A"},
                    {"track_id": 3, "bbox": _box(700, 410), "conf": 0.9, "team": "A"},
                ],
            })
            reads[f"{fi}:2"] = {"reads": []}
            reads[f"{fi}:3"] = {"reads": [["19", 0.95]]}
        tracks = {"frames": frames}
        split = split_and_name(tracks, reads, roster={"19": "player_01"}, team="A")
        pitch = {}
        for f in tracks["frames"]:
            fi = f["win_frame"]
            for t in f["tracks"]:
                pitch[(fi, t["track_id"])] = (20.0 + t["track_id"], 15.0)
        drawn, applied, _log = carry_over_names(
            split["pieces"], split["drawn"], split["split_log"], tracks, split["reads"],
            roster={"19": "player_01"}, pitch_at=pitch,
        )
        for fi in range(30, 50):
            nums = [drawn[(fi, tid)][0] for tid in (2, 3) if (fi, tid) in drawn]
            self.assertLessEqual(nums.count("19"), 1, (fi, nums, applied))

    def test_partial_reads_block_wrong_carry(self):
        tracks, reads_json = _tracks_two_pieces()
        for fi in range(30, 50):
            reads_json[f"{fi}:2"] = {"reads": [["4", 0.9]]}
        split = split_and_name(tracks, reads_json, roster={"19": "player_01", "14": "player_02"}, team="A")
        pitch = {(f["win_frame"], t["track_id"]): (20.0, 15.0)
                 for f in tracks["frames"] for t in f["tracks"]}
        drawn, applied, log = carry_over_names(
            split["pieces"], split["drawn"], split["split_log"], tracks, split["reads"],
            roster={"19": "player_01", "14": "player_02"}, pitch_at=pitch,
        )
        carried = [v[0] for (fi, tid), v in drawn.items() if tid == 2]
        self.assertFalse(carried)
        self.assertTrue(any("digit reads disagree" in (row.get("rejected") or []) for row in log) or not applied)


if __name__ == "__main__":
    unittest.main()
