import json
import os
import subprocess
import sys
import tempfile
import unittest
import cv2
import numpy as np

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from player_profiles import (
    aggregate_visual_profile,
    are_profiles_compatible,
    count_cooccurrence_conflicts,
    enforce_cooccurrence_exclusion,
    extract_hair_shoe_features,
    extract_valid_jersey_candidates,
    load_roster,
    profile_mismatch_penalty,
    resolve_track_consensus,
)
from render_overlay import format_badge_text


def _make_player_crop(hair_bgr, torso_bgr, shoe_bgr, h=120, w=50):
    """Build a synthetic player crop on green turf background."""
    # Green turf background in BGR (HSV hue ~60, high sat)
    img = np.full((h, w, 3), (40, 170, 40), dtype=np.uint8)
    # Head/hair band (top 0..16%, central width)
    img[0:int(0.16 * h), int(0.28 * w):int(0.72 * w)] = hair_bgr
    # Torso band
    img[int(0.18 * h):int(0.65 * h), int(0.20 * w):int(0.80 * w)] = torso_bgr
    # Shoe/cleat band (bottom 88..100%)
    img[int(0.88 * h):h, int(0.22 * w):int(0.78 * w)] = shoe_bgr
    return img


class TestPlayerProfilesLayer1(unittest.TestCase):
    def test_hair_shoe_extraction_separates_blonde_and_dark_hair(self):
        blonde_crop = _make_player_crop(
            hair_bgr=(140, 220, 240),  # bright blonde
            torso_bgr=(180, 70, 30),
            shoe_bgr=(240, 240, 240),  # bright cleats
        )
        dark_crop = _make_player_crop(
            hair_bgr=(25, 25, 30),     # very dark hair
            torso_bgr=(180, 70, 30),
            shoe_bgr=(30, 30, 30),     # black cleats
        )
        f_blonde = extract_hair_shoe_features(blonde_crop)
        f_dark = extract_hair_shoe_features(dark_crop)

        self.assertIsNotNone(f_blonde["hair_lab"])
        self.assertIsNotNone(f_dark["hair_lab"])
        self.assertIsNotNone(f_blonde["shoe_lab"])
        self.assertIsNotNone(f_dark["shoe_lab"])
        # Blonde hair should have much higher luminance L than dark hair
        self.assertGreater(f_blonde["hair_lab"][0] - f_dark["hair_lab"][0], 100.0)
        self.assertGreater(f_blonde["shoe_lab"][0] - f_dark["shoe_lab"][0], 100.0)

    def test_mismatch_veto_and_compatible_boost(self):
        blonde_crop = _make_player_crop((140, 220, 240), (180, 70, 30), (240, 240, 240))
        dark_crop = _make_player_crop((25, 25, 30), (180, 70, 30), (30, 30, 30))

        p_blonde_1 = aggregate_visual_profile(
            [extract_hair_shoe_features(blonde_crop) for _ in range(4)],
            reid_embeddings=[np.array([1.0, 0.0, 0.0])],
        )
        p_blonde_2 = aggregate_visual_profile(
            [extract_hair_shoe_features(blonde_crop) for _ in range(4)],
            reid_embeddings=[np.array([0.99, 0.05, 0.0])],
        )
        p_dark = aggregate_visual_profile(
            [extract_hair_shoe_features(dark_crop) for _ in range(4)],
            reid_embeddings=[np.array([0.0, 1.0, 0.0])],
        )

        # Compatible blonde fragments
        self.assertTrue(are_profiles_compatible(p_blonde_1, p_blonde_2))
        pen_same = profile_mismatch_penalty(p_blonde_1, p_blonde_2)
        self.assertIsNotNone(pen_same)
        self.assertLess(pen_same, 0.0)

        # Blonde vs dark hair -> hard veto
        self.assertFalse(are_profiles_compatible(p_blonde_1, p_dark))
        self.assertIsNone(profile_mismatch_penalty(p_blonde_1, p_dark, check_veto=True))

    def test_jersey_conflict_hard_veto_and_match_bonus(self):
        pa = {"hair_lab": [120.0, 5.0, 5.0], "n_hair_samples": 3, "jersey_number": "12"}
        pb_conflict = {"hair_lab": [120.0, 5.0, 5.0], "n_hair_samples": 3, "jersey_number": "24"}
        pb_match = {"hair_lab": [122.0, 5.0, 6.0], "n_hair_samples": 3, "jersey_number": "12"}

        self.assertFalse(are_profiles_compatible(pa, pb_conflict))
        self.assertIsNone(profile_mismatch_penalty(pa, pb_conflict))

        self.assertTrue(are_profiles_compatible(pa, pb_match))
        pen = profile_mismatch_penalty(pa, pb_match)
        self.assertIsNotNone(pen)
        self.assertLess(pen, -0.3)


class TestPlayerProfilesLayer2(unittest.TestCase):
    def test_load_roster_structured_and_simple_schemas(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = os.path.join(d, "structured.json")
            with open(p1, "w", encoding="utf-8") as f:
                json.dump({
                    "team": "Home Team",
                    "kit_color": "blue",
                    "players": {
                        "12": {"first_name": "Player", "last_name": "Twelve", "role": "field"},
                        "7": {"first_name": "Player", "last_name": "Seven", "role": "field"},
                        "24": {"first_name": "Player", "last_name": "TwentyFour", "role": "field"},
                    },
                    "goalkeepers": [{"first_name": "Keeper", "last_name": "One", "jersey": "99"}],
                    "inactive": [{"first_name": "Player", "last_name": "Seven", "jersey": "7", "status": "inactive"}],
                }, f)
            r = load_roster(p1)
            self.assertEqual(r["active_jerseys"], {"12", "24", "99"})
            self.assertNotIn("7", r["active_jerseys"])
            self.assertEqual(r["players"]["12"]["name"], "Player Twelve")

            r_all = load_roster(p1, include_inactive=True)
            self.assertIn("7", r_all["active_jerseys"])

            p2 = os.path.join(d, "simple.json")
            with open(p2, "w", encoding="utf-8") as f:
                json.dump({"12": "Player 12", "24": "Player 24"}, f)
            r2 = load_roster(p2)
            self.assertEqual(r2["active_jerseys"], {"12", "24"})
            self.assertEqual(r2["players"]["24"]["name"], "Player 24")

    def test_roster_constraint_filtering(self):
        valid = {"2", "12", "24"}
        raw_ocr = [
            ([[0, 0], [10, 0], [10, 10], [0, 10]], "12", 0.91),
            ([[0, 0], [10, 0], [10, 10], [0, 10]], "88", 0.99),   # not on roster -> rejected
            ([[0, 0], [10, 0], [10, 10], [0, 10]], "2", 0.72),    # single digit below 0.80 -> rejected
            ([[0, 0], [10, 0], [10, 10], [0, 10]], "2", 0.88),    # single digit >= 0.80 -> kept
            ([[0, 0], [10, 0], [10, 10], [0, 10]], "24", 0.50),   # below 0.65 -> rejected
        ]
        hits = extract_valid_jersey_candidates(raw_ocr, valid, min_conf=0.65, min_single_digit_conf=0.80)
        self.assertEqual(hits, [("12", 0.91), ("2", 0.88)])

    def test_multi_frame_consensus(self):
        # Clear consensus
        reads_ok = [(10, "12", 0.90), (40, "12", 0.88), (80, "12", 0.92), (100, "24", 0.70)]
        cons = resolve_track_consensus(reads_ok, min_votes=2, min_mean_conf=0.72, min_margin=1.5)
        self.assertIsNotNone(cons)
        self.assertEqual(cons["jersey_number"], "12")
        self.assertEqual(cons["n_votes"], 3)

        # Ambiguous tie -> abstain
        reads_tie = [(10, "12", 0.85), (20, "12", 0.84), (30, "24", 0.86), (40, "24", 0.83)]
        self.assertIsNone(resolve_track_consensus(reads_tie, min_votes=2, min_margin=1.5))

        # Single vote -> abstain
        self.assertIsNone(resolve_track_consensus([(10, "12", 0.98)], min_votes=2))

    def test_cooccurrence_mutual_exclusion(self):
        track_frames = {
            1: {10, 11, 12, 13, 14},
            2: {12, 13, 14, 15, 16},  # overlaps with track 1
            3: {50, 51, 52, 53},      # disjoint from track 1
        }
        assignments = {
            1: {"jersey_number": "12", "player_name": "Player 12", "confidence": 0.95, "n_votes": 4, "vote_score": 4.56},
            2: {"jersey_number": "12", "player_name": "Player 12", "confidence": 0.80, "n_votes": 2, "vote_score": 1.92},
            3: {"jersey_number": "12", "player_name": "Player 12", "confidence": 0.90, "n_votes": 3, "vote_score": 3.24},
        }
        self.assertEqual(count_cooccurrence_conflicts(track_frames, assignments), 1)
        cleaned, n_demoted = enforce_cooccurrence_exclusion(track_frames, assignments)
        self.assertEqual(n_demoted, 1)
        self.assertEqual(count_cooccurrence_conflicts(track_frames, cleaned), 0)
        # Track 1 (stronger) and Track 3 (non-overlapping) keep #12; Track 2 is demoted
        self.assertEqual(cleaned[1]["jersey_number"], "12")
        self.assertIsNone(cleaned[2]["jersey_number"])
        self.assertIsNone(cleaned[2]["player_name"])
        self.assertEqual(cleaned[3]["jersey_number"], "12")


class TestOverlayAndStitchIntegration(unittest.TestCase):
    def test_format_badge_text_with_and_without_profiles(self):
        # Backward compatible defaults
        self.assertEqual(format_badge_text("A", 5), "#5")
        self.assertEqual(format_badge_text("umpire", 33), "UMP #33")
        self.assertEqual(format_badge_text("gk", 12), "GK #12")

        # Verified with player name
        prof_named = {"jersey_number": "12", "player_name": "Player 12"}
        self.assertEqual(format_badge_text("A", 5, profile=prof_named, show_team_suffix=True), "#12 Player 12")

        # Verified without player name
        prof_num_only = {"jersey_number": "12", "player_name": None}
        self.assertEqual(format_badge_text("A", 5, profile=prof_num_only, show_team_suffix=True), "#12 A")

        # Unverified track keeps #<track_id> <team>
        prof_unverified = {"jersey_number": None, "player_name": None}
        self.assertEqual(format_badge_text("A", 5, profile=prof_unverified, show_team_suffix=True), "#5 A")

    def test_stitch_tracks_vetoes_conflicting_jerseys(self):
        with tempfile.TemporaryDirectory() as d:
            # Two tracklets for Team A separated by a 5-frame gap at the same position
            frames = []
            teams = []
            for f in range(30):
                if f < 12:
                    frames.append({"win_frame": f, "tracks": [{"track_id": 1, "bbox": [100, 100, 150, 220], "conf": 0.9}]})
                    teams.append(["A"])
                elif f >= 17:
                    frames.append({"win_frame": f, "tracks": [{"track_id": 2, "bbox": [102, 100, 152, 220], "conf": 0.9}]})
                    teams.append(["A"])
                else:
                    frames.append({"win_frame": f, "tracks": []})
                    teams.append([])
            inp_p = os.path.join(d, "inp.json")
            tm_p = os.path.join(d, "teams.json")
            prof_conflict_p = os.path.join(d, "prof_conflict.json")
            prof_match_p = os.path.join(d, "prof_match.json")
            out_conflict_p = os.path.join(d, "out_conflict.json")
            out_match_p = os.path.join(d, "out_match.json")

            with open(inp_p, "w", encoding="utf-8") as f:
                json.dump({"n_frames": 30, "frames": frames}, f)
            with open(tm_p, "w", encoding="utf-8") as f:
                json.dump({"teams": teams}, f)
            with open(prof_conflict_p, "w", encoding="utf-8") as f:
                json.dump({"tracks": {"1": {"jersey_number": "12"}, "2": {"jersey_number": "24"}}}, f)
            with open(prof_match_p, "w", encoding="utf-8") as f:
                json.dump({"tracks": {"1": {"jersey_number": "12"}, "2": {"jersey_number": "12"}}}, f)

            base_cmd = [
                sys.executable, os.path.join(SRC, "stitch_tracks.py"),
                "--inp", inp_p, "--team_json", tm_p, "--no_pan", "--interp_max_gap", "0",
            ]
            subprocess.run(base_cmd + ["--player_profiles", prof_conflict_p, "--out", out_conflict_p],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            subprocess.run(base_cmd + ["--player_profiles", prof_match_p, "--out", out_match_p],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            with open(out_conflict_p, "r", encoding="utf-8") as f:
                res_conflict = json.load(f)
            with open(out_match_p, "r", encoding="utf-8") as f:
                res_match = json.load(f)

            # Conflicting jerseys must NOT link (2 output IDs); matching jerseys link (1 output ID)
            self.assertEqual(res_conflict["n_output_ids"], 2)
            self.assertEqual(res_match["n_output_ids"], 1)


if __name__ == "__main__":
    unittest.main()
