import os
import sys
import unittest
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import rescue_role_prior as rrp


class RescueRolePriorTests(unittest.TestCase):
    def _make_inputs(self, tracks_spec, reads, kit_team_by_tid, hair_by_tid, drawn_base=None):
        frames = []
        by_f = {}
        bands_rows = []
        hair_rows = []
        for tid, flist, bbox_fn in tracks_spec:
            kit_vec = [20.0, 5.0, -30.0] if kit_team_by_tid[tid] == "A" else [90.0, 0.0, 0.0]
            hvec = hair_by_tid[tid]
            for fi in flist:
                bb = bbox_fn(fi)
                by_f.setdefault(fi, []).append({"track_id": tid, "team": "A", "staff": False, "conf": 0.9, "bbox": bb})
                bands_rows.append([fi, tid, 0, 0, *kit_vec, *kit_vec, *kit_vec])
                hair_rows.append([fi, tid, *hvec])
        for fi in sorted(by_f):
            frames.append({"win_frame": fi, "tracks": by_f[fi]})
        T = {"frames": frames}
        cmodel = {
            "shirt": {"mu": [0, 0, 0], "sd": [1, 1, 1], "centres": [[20, 5, -30], [90, 0, 0]], "team": ["A", "B"]},
            "sock": {"mu": [0, 0, 0], "sd": [1, 1, 1], "centres": [[20, 5, -30], [90, 0, 0]], "team": ["A", "B"]},
        }
        inputs = {
            "bands": np.array(bands_rows, dtype=float),
            "hair": np.array(hair_rows, dtype=float),
            "cluster_model": cmodel,
            "roster": {"4", "9", "13", "14", "20", "22"},
            "team": "A",
        }
        H = np.broadcast_to(np.eye(3)[None, :, :], (500, 3, 3)).copy()
        extra = {"raw_reads": reads, "H": H, "gk_numbers": {"9"}}
        return T, inputs, extra, drawn_base or {}

    def test_gk_excluded_and_strong_two_digit_rescued(self):
        # Track 10 has 4 strong reads of '20'; Track 11 has 5 reads of '9' (GK, must be excluded)
        T, inputs, extra, D_base = self._make_inputs(
            [
                (10, list(range(100, 130)), lambda f: [100, 100, 140, 220]),
                (11, list(range(100, 130)), lambda f: [300, 100, 340, 220]),
            ],
            reads={
                10: [(110, "20", 0.95), (111, "20", 0.92), (112, "20", 0.90), (113, "20", 0.88)],
                11: [(110, "9", 0.99), (111, "9", 0.99), (112, "9", 0.99), (113, "9", 0.99), (114, "9", 0.99)],
            },
            kit_team_by_tid={10: "A", 11: "A"},
            hair_by_tid={10: [40, 5, 5, 50, 5, 5], 11: [60, 5, 5, 70, 5, 5]},
        )
        D_out, rep = rrp.rescue_and_role_prior({}, D_base, T, inputs, extra)
        self.assertEqual(D_out.get((115, 10))[0], "20")
        self.assertIsNone(D_out.get((115, 11)))  # #9 GK never named on outfield track

    def test_never_14_read_as_4_and_never_opponent_kit(self):
        # Track 20 has 6 reads of '4' plus 1 read of '14' -> must NOT rescue as '4'
        # Track 21 has opponent kit -> must NOT rescue even with strong reads of '20'
        T, inputs, extra, D_base = self._make_inputs(
            [
                (20, list(range(100, 130)), lambda f: [100, 100, 140, 220]),
                (21, list(range(100, 130)), lambda f: [300, 100, 340, 220]),
            ],
            reads={
                20: [(105, "4", 0.95), (106, "4", 0.95), (107, "4", 0.95), (108, "4", 0.95), (109, "4", 0.95), (110, "14", 0.65)],
                21: [(105, "20", 0.99), (106, "20", 0.99), (107, "20", 0.99), (108, "20", 0.99)],
            },
            kit_team_by_tid={20: "A", 21: "B"},
            hair_by_tid={20: [40, 5, 5, 50, 5, 5], 21: [60, 5, 5, 70, 5, 5]},
        )
        D_out, _ = rrp.rescue_and_role_prior({}, D_base, T, inputs, extra)
        self.assertIsNone(D_out.get((110, 20)))
        self.assertIsNone(D_out.get((110, 21)))

    def test_once_per_frame_respected(self):
        # Track 30 already named '20'; Track 31 has reads of '20' in same frames -> must NOT double-name '20'
        T, inputs, extra, _ = self._make_inputs(
            [
                (30, list(range(100, 130)), lambda f: [100, 100, 140, 220]),
                (31, list(range(100, 130)), lambda f: [300, 100, 340, 220]),
            ],
            reads={31: [(110, "20", 0.95), (111, "20", 0.95), (112, "20", 0.95), (113, "20", 0.95)]},
            kit_team_by_tid={30: "A", 31: "A"},
            hair_by_tid={30: [40, 5, 5, 50, 5, 5], 31: [60, 5, 5, 70, 5, 5]},
        )
        D = {(fi, 30): ("20", "piece_confirmed") for fi in range(100, 130)}
        D_out, _ = rrp.rescue_and_role_prior(D, D, T, inputs, extra)
        self.assertEqual(D_out[(115, 30)][0], "20")
        self.assertIsNone(D_out.get((115, 31)))

    def test_role_prior_never_names_on_position_alone(self):
        # Confident frames learn #4 at (45, 35) with dark hair [20,...] and #13 at (70, 20) with blonde hair [85,...].
        # Track 50 stands at #4's exact position (45, 35) at opening frame 10..40, but has blonde hair [85,...] -> must NOT name #4!
        T, inputs, extra, _ = self._make_inputs(
            [
                (40, list(range(200, 230)), lambda f: [40, 10, 50, 35]),
                (41, list(range(200, 230)), lambda f: [65, 5, 75, 20]),
                (50, list(range(10, 40)), lambda f: [40, 10, 50, 35]),
            ],
            reads={},
            kit_team_by_tid={40: "A", 41: "A", 50: "A"},
            hair_by_tid={
                40: [20, 2, 2, 25, 2, 2],
                41: [85, 10, 20, 90, 10, 20],
                50: [85, 10, 20, 90, 10, 20],  # wrong hair for #4, wrong position for #13
            },
        )
        D_base = {}
        for fi in range(200, 230):
            D_base[(fi, 40)] = ("4", "piece_confirmed")
            D_base[(fi, 41)] = ("13", "piece_confirmed")
        D_out, _ = rrp.rescue_and_role_prior(D_base, D_base, T, inputs, extra)
        self.assertIsNone(D_out.get((20, 50)))


if __name__ == "__main__":
    unittest.main()
