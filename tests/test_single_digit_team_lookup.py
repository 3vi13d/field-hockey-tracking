import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from single_digit import confirm_single_digits


class TestSingleDigitTeamLookup(unittest.TestCase):
    def run_case(self, teams, conf=0.85):
        pieces = [
            dict(tid=1, start=0, end=1, frames=[0, 1]),
            dict(tid=1, start=2, end=3, frames=[2, 3]),
        ]
        frames = [dict(win_frame=f, tracks=[dict(track_id=1, bbox=[100, 100, 140, 190], conf=conf, team="A")])
                  for f in range(4)]
        cache = {}
        lookup = {}
        for i, p in enumerate(pieces):
            cache[str(i)] = dict(digit="3", conf_med=conf, kit_med=0.2, frac_white=0.2,
                                 n_other=0, team_frac=1.0, internal_cuts=[],
                                 frames=[[f, True, False] for f in p["frames"]], piece_reads=[])
            if teams[i] is not None:
                lookup[str(i)] = dict(tid=1, start=p["start"], end=p["end"],
                                      shirt=teams[i][0], sock=teams[i][1])
        split = dict(pieces=pieces, names={0: None, 1: None}, drawn={})
        return confirm_single_digits(split, dict(frames=frames), {}, cache=cache, team_lookup=lookup), split, cache, lookup

    def test_shirt_and_socks_confirm_only_their_own_piece(self):
        for other in [("A", "B"), ("B", "A"), ("B", "B"), ("A", None), (None, None), None]:
            result, split, cache, lookup = self.run_case([("A", "A"), other])
            self.assertEqual(result["drawn"], {(0, 1): ("3", "single_digit_clean"),
                                               (1, 1): ("3", "single_digit_clean")})

    def test_other_rules_still_apply(self):
        result, *_ = self.run_case([("A", "A"), ("A", "A")], conf=0.4)
        self.assertEqual(result["drawn"], {})

    def test_mismatched_lookup_is_rejected(self):
        _, split, cache, lookup = self.run_case([("A", "A"), None])
        lookup["0"]["end"] = 9
        with self.assertRaises(ValueError):
            confirm_single_digits(split, {"frames": []}, {}, cache=cache, team_lookup=lookup)


if __name__ == "__main__":
    unittest.main()
