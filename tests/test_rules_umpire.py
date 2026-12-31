import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import pickle
from unittest import mock

import rules_layer as rl
import rules_umpire as ru
import safe_output as wg
import umpire_kit as uk
from asymmetric_kit_assignment import bbox_key


class RulesUmpireTest(unittest.TestCase):
    def test_median_matches_numpy(self):
        rng = np.random.default_rng(0)
        for n in range(1, 40):
            a = rng.normal(size=(n, 3))
            self.assertEqual(rl._median0(a).tobytes(), np.median(a, 0).tobytes())

    def test_adaptive_lookup_matches_full_parse(self):
        frames = [dict(win_frame=i, tracks=[dict(bbox=[i, 0, 10, 20]), dict(bbox=[i + 5.04, 1, 9, 9]),
                                            dict(bbox=[i, 0, 10, 20])]) for i in range(20)]
        teams = [["A", "B", "gk"] for _ in frames]
        for indent in (None, 1):
            with tempfile.TemporaryDirectory() as root:
                os.mkdir(os.path.join(root, "_pipeline"))
                with open(os.path.join(root, "_pipeline/tracks_pitch_filtered.json"), "w") as f:
                    json.dump(dict(version=1, frames=frames), f, indent=indent)
                with open(os.path.join(root, "_pipeline/teams_raw_v2.json"), "w") as f:
                    json.dump(dict(teams=teams), f)
                ad = uk.Adaptive(root)
                self.assertEqual(ad.get((3, bbox_key([3, 0, 10, 20]))), "gk")
                self.assertEqual(ad.get((3, uk._key([8.04, 1, 9, 9]))), "B")
                self.assertIsNone(ad.get((3, bbox_key([3, 0, 11, 20]))))
                self.assertIsNone(ad.get((99, bbox_key([0, 0, 1, 1]))))
                self.assertEqual(ad.text is not None, indent is None)


    def test_combined_run_hands_over_in_memory(self):
        with tempfile.TemporaryDirectory() as root:
            tracks, drawn = os.path.join(root, "t.json"), os.path.join(root, "d.pkl")
            with open(tracks, "w") as f:
                json.dump(dict(frames=[]), f)
            with open(drawn, "wb") as f:
                pickle.dump(dict(drawn={}), f)
            mid_d, mid_t = dict(drawn={(0, 1): None}), dict(frames=[], stage="rules")
            out_d, out_t = dict(drawn={}), dict(frames=[], stage="umpire")
            args = [root, "--tracks", tracks, "--drawn", drawn, "--features", "f", "--model", "m",
                    "--bands", "b", "--homography", "h", "--venue", "home",
                    "--umpire", root, "--bands", "b", "--model", "m", "--video", "v"]
            saved = wg._run_dir
            import contextlib
            import home_kit_cache as hkc
            import home_kit_hue as hkh
            import name_conservation as nc
            import rescue_role_prior as rrp
            import umpire_labels
            import sock_shoe_split as sss
            one = sys.modules.get("one_player_one_box") or __import__("one_player_one_box")
            patches = [
                mock.patch.object(hkc, "resolve", return_value="cache"),
                mock.patch.object(hkc, "Stored", return_value=mock.MagicMock()),
                mock.patch.object(hkh, "restore_home_kit", return_value=None),
                mock.patch.object(nc, "load_chain", return_value=(None, None, None)),
                mock.patch.object(nc, "pipeline_frame_size", return_value=None),
                mock.patch.object(nc, "apply_from_chain", side_effect=lambda root, path, D, *a, **k: (D, {})),
                mock.patch.object(rrp, "load_extra", return_value={}),
                mock.patch.object(rrp, "rescue_and_role_prior", side_effect=lambda D, *a, **k: (D, {})),
                mock.patch.object(umpire_labels, "assign_umpire_labels", return_value=None),
                mock.patch.object(__import__("named_low_confidence"), "load_roster_rules", return_value={}),
                mock.patch.object(sss, "apply", return_value={}),
                mock.patch.object(one, "resolve", return_value={}),
            ]
            try:
                with contextlib.ExitStack() as stack, \
                        mock.patch.object(rl, "compute", return_value=(mid_d, mid_t, {"k": 1}, {"r": 1})), \
                        mock.patch.object(uk, "compute", return_value=(out_d, out_t, {"u": 1})) as ump:
                    for patcher in patches:
                        stack.enter_context(patcher)
                    ru.main(args)
            finally:
                wg._run_dir = saved
                os.environ.pop("FHT_RUN_DIR", None)
            self.assertIs(ump.call_args[0][1], mid_t)
            self.assertIs(ump.call_args[0][2], mid_d)
            run = next(os.path.join(root, d) for d in os.listdir(root) if d.startswith("rules_umpire_"))
            with open(os.path.join(run, "umpire", "tracks_local_umpire.json")) as f:
                self.assertEqual(json.load(f)["stage"], "umpire")
            self.assertTrue(os.path.isfile(os.path.join(run, "rules", "rules_lookup.pkl")))


if __name__ == "__main__":
    unittest.main()
