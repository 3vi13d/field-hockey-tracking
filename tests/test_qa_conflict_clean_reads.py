
import json
import pickle
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import qa_checks as q


def tracks(n=3, number="4"):
    return {"frames": [
        {"win_frame": i, "tracks": [{
            "track_id": 1, "v5_identity_source": "propagated",
            "roster_profile": {"jersey_number": number},
        }]} for i in range(n)
    ]}


def reads(*items):
    out = {}
    for fi, txt, cf in items:
        out.setdefault(f"{fi}:1", {"reads": []})["reads"].append([txt, cf])
    return out


ROSTER = {"4", "5", "9", "14"}


def test_own_clear_reads_outweigh_other_clean_reads():
    r = reads((0, "4", .95), (1, "4", .80), (2, "4", .91),
              (3, "5", .99), (4, "5", .98), (5, "9", .85))
    assert q.check_propagated_name_conflict(tracks(), r, ROSTER)["conflicts"] == 0


def test_dominant_other_number_is_conflict():
    r = reads((0, "4", .9), (1, "9", .9), (2, "9", .9))
    result = q.check_propagated_name_conflict(tracks(), r, ROSTER)
    assert result["status"] == "FAIL"
    assert result["conflicts"] == 3
    assert result["examples"][0] == (0, 1, "4", 1, "9")


def test_single_confident_conflicting_read_is_not_enough():
    r = reads((0, "5", .99))
    assert q.check_propagated_name_conflict(tracks(), r, ROSTER)["status"] == "PASS"


def test_duplicate_reads_in_one_frame_count_once():
    r = reads((0, "5", .99), (0, "5", .98))
    assert q.check_propagated_name_conflict(tracks(), r, ROSTER)["status"] == "PASS"


def test_low_confidence_and_non_numeric_reads_do_not_count():
    r = reads((0, "4", .9), (1, "9", .9), (2, "9", .9),
              (3, "4", .79), (4, "4", .79), (5, "TEAM", .99))
    assert q.check_propagated_name_conflict(tracks(), r, ROSTER)["conflicts"] == 3
    r2 = reads((0, "9", .79), (1, "9", .79), (2, "TEAM", .99), (3, "TEAM", .99))
    assert q.check_propagated_name_conflict(tracks(), r2, None)["status"] == "PASS"


def test_tie_does_not_dominate():
    r = reads((0, "4", .9), (1, "4", .9), (2, "9", .9), (3, "9", .9))
    assert q.check_propagated_name_conflict(tracks(), r, ROSTER)["status"] == "PASS"


def test_own_clear_reads_count_when_roster_omits_drawn_number():
    r = reads((0, "4", .9), (1, "4", .9), (2, "4", .9), (3, "9", .9), (4, "9", .9))
    assert q.check_propagated_name_conflict(tracks(), r, {"9"})["status"] == "PASS"


def test_conflicts_are_evaluated_per_piece():
    r = reads((0, "9", .9), (1, "9", .9), (2, "4", .9))
    pieces = {(1, 0): 10, (1, 1): 10, (1, 2): 11}
    result = q.check_propagated_name_conflict(tracks(), r, ROSTER, piece_of=pieces)
    assert [x[0] for x in result["examples"]] == [0, 1]
    later = reads((10, "9", .9), (11, "9", .9))
    later_pieces = {(1, 0): 11, (1, 10): 12, (1, 11): 12}
    assert q.check_propagated_name_conflict(tracks(1), later, ROSTER, piece_of=later_pieces)["conflicts"] == 0
    assert q.check_propagated_name_conflict(tracks(1), later, ROSTER)["conflicts"] == 1


def test_partial_digit_still_compatible():
    r = reads((0, "4", .9), (1, "4", .9))
    assert q.check_propagated_name_conflict(tracks(number="14"), r, ROSTER)["status"] == "PASS"


def test_missing_reads_still_fail():
    assert q.check_propagated_name_conflict(tracks(), None, ROSTER)["status"] == "FAIL"


def test_roster_override(tmp_path):
    profiles = tmp_path / "player_profiles.json"
    profiles.write_text(json.dumps({"tracks": {}}))
    assert q.profile_roster_additions(str(profiles), {}) == {}
    override = tmp_path / "player_profiles_roster_override.json"
    override.write_text(json.dumps({"add": {"4": {"player_name": "Player Four", "team": "A"}}}))
    assert set(q.profile_roster_additions(str(profiles), {})) == {"4"}
    saved = {"summary": {"roster_additions": {"11": {"player_name": "Player Eleven"}}}}
    assert set(q.profile_roster_additions(str(profiles), saved)) == {"4", "11"}
    override.write_text(json.dumps({"add": {"X": {"player_name": "Bad"}}}))
    with pytest.raises(ValueError):
        q.profile_roster_additions(str(profiles), {})


def test_load_pieces_beside_tracks(tmp_path):
    tp = tmp_path / "tracks.json"
    tp.write_text("{}")
    assert q.load_conflict_pieces(str(tp)) is None
    dp = tmp_path / "game_drawn.pkl"
    with open(dp, "wb") as f:
        pickle.dump({"piece_of": {(1, 0): 3}}, f)
    assert q.load_conflict_pieces(str(tp)) == {(1, 0): 3}
    assert q.load_conflict_pieces(None, str(dp)) == {(1, 0): 3}
