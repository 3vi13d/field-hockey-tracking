import os
import sys
import unittest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from render_overlay import format_badge_text, resolve_track_profile


def _badge(track, team, profiles_map=None):
    prof = resolve_track_profile(track, team, profiles_map)
    return format_badge_text(
        team,
        track["track_id"],
        profile=prof,
        show_team_suffix=(profiles_map is not None),
        umpire_label=track.get("umpire_label"),
    )


class TestRenderOverlayNames(unittest.TestCase):
    def test_confirmed_roster_profile_draws_name_without_profiles_map(self):
        track = {
            "track_id": 8,
            "team": "A",
            "roster_confirmed": True,
            "confirmed_jersey": "14",
            "roster_profile": {"jersey_number": "14", "player_name": "player_01", "team": "A"},
        }
        self.assertEqual(_badge(track, "A", profiles_map=None), "#14 player_01")

    def test_unconfirmed_track_falls_back_to_bare_id(self):
        named = {"jersey_number": "14", "player_name": "player_01", "team": "A"}
        missing = {"track_id": 8, "team": "A", "roster_profile": named, "confirmed_jersey": "14"}
        explicit = dict(missing, roster_confirmed=False)
        self.assertEqual(_badge(missing, "A"), "#8")
        self.assertEqual(_badge(explicit, "A"), "#8")

    def test_mismatched_confirmed_jersey_suppresses_name(self):
        track = {
            "track_id": 8,
            "team": "A",
            "roster_confirmed": True,
            "confirmed_jersey": "11",
            "roster_profile": {"jersey_number": "14", "player_name": "player_01", "team": "A"},
        }
        self.assertEqual(_badge(track, "A"), "#8")

    def test_cross_team_mismatch_suppressed_side_gk_allowed(self):
        profile = {"jersey_number": "14", "player_name": "player_01", "team": "A"}
        cross = {
            "track_id": 8,
            "team": "B",
            "roster_confirmed": True,
            "confirmed_jersey": "14",
            "roster_profile": profile,
        }
        self.assertEqual(_badge(cross, "B"), "#8")
        gk = {
            "track_id": 3,
            "team": "A_gk",
            "roster_confirmed": True,
            "confirmed_jersey": "14",
            "roster_profile": profile,
        }
        self.assertEqual(
            format_badge_text("gk", 3, profile=resolve_track_profile(gk, "A_gk"), umpire_label=None),
            "GK #14 player_01",
        )
        self.assertIsNotNone(resolve_track_profile(gk, "A_gk"))
        self.assertIsNone(resolve_track_profile(cross, "B"))

    def test_custom_umpire_label_overrides_default(self):
        self.assertEqual(format_badge_text("umpire", 33, umpire_label="Umpire 1"), "Umpire 1")
        self.assertEqual(format_badge_text("umpire", 33, umpire_label=None), "UMP #33")
        self.assertEqual(format_badge_text("umpire", 33), "UMP #33")
        track = {"track_id": 33, "team": "umpire", "umpire_label": "Umpire 2"}
        self.assertEqual(_badge(track, "umpire"), "Umpire 2")


if __name__ == "__main__":
    unittest.main()
