import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import team_rejoin as tr
import home_kit_hue as hkh


def _make_rows(extra):
    rows = []
    for i in range(25):
        # team A: shirt_a=10, mid=(40, 10, -25), sock=(40, 5, -13)
        rows.append([i, 1, 0, 0, 50, 10, -10, 40, 10, -25, 40, 5, -13])
        # team B: shirt_a=3, mid=(80, 2, 0), sock=(60, 20, 8)
        rows.append([i, 2, 1, 0, 85, 3, 2, 80, 2, 0, 60, 20, 8])
    rows.extend(extra)
    return np.asarray(rows, dtype=float)


def _box(tid, pid, team, x=100, y=100, h=100, named=False):
    b = {"track_id": tid, "team": team, "bbox": [x, y, x + 40, y + h], "conf": 0.9}
    if pid is not None:
        b["profile_track_id"] = pid
    if named:
        b["roster_confirmed"] = True
        b["roster_profile"] = {"jersey_number": "13", "player_name": "Josie Stout", "team": "A"}
    return b


def test_rejoins_split_away_group_and_keeps_ids():
    frames = []
    extra = []
    for fi in range(100, 110):
        frames.append({"win_frame": fi, "tracks": [_box(10, 10, "A")]})
        extra.append([fi, 10, 0, 0, 85, 2, -5, 80, 1, -5, 60, 18, -10])
    for fi in range(110, 120):
        frames.append({"win_frame": fi, "tracks": [_box(11, 10, "B")]})
        extra.append([fi, 11, 1, 0, 85, 2, 0, 80, 1, 0, 60, 21, 5])
    T = {"frames": frames}
    D = {"drawn": {}}
    rep = tr.apply(T, D, _make_rows(extra))
    assert rep["applied"] is True
    assert rep["groups"] == 1
    assert rep["boxes"] == 10
    assert all(fr["tracks"][0]["team"] == "B" for fr in T["frames"])
    assert [fr["tracks"][0]["track_id"] for fr in T["frames"][:10]] == [10] * 10
    assert [fr["tracks"][0]["track_id"] for fr in T["frames"][10:]] == [11] * 10


def test_rejoins_within_track_away_run_and_protects_home_run():
    """Rebuild baseline without profile_track_id: single track with B -> A(away) -> A(home)."""
    frames = []
    extra = []
    # Track 40 without profile_track_id: B(100..109), A(110..115, away kit)
    for fi in range(100, 110):
        frames.append({"win_frame": fi, "tracks": [_box(40, None, "B")]})
        extra.append([fi, 40, 1, 0, 85, 2, 0, 80, 1, 0, 60, 22, 4])
    for fi in range(110, 116):
        frames.append({"win_frame": fi, "tracks": [_box(40, None, "A")]})
        extra.append([fi, 40, 0, 0, 85, 3, -2, 80, 1, -2, 60, 24, 1])
    # Track 50 without profile_track_id: B(200..215, away kit) -> A(216..225, home blue kit after ID switch)
    for fi in range(200, 216):
        frames.append({"win_frame": fi, "tracks": [_box(50, None, "B")]})
        extra.append([fi, 50, 1, 0, 85, 2, 0, 80, 1, 0, 60, 22, 4])
    for fi in range(216, 226):
        frames.append({"win_frame": fi, "tracks": [_box(50, None, "A")]})
        extra.append([fi, 50, 0, 0, 50, 11, -12, 40, 11, -25, 40, 4, -14])
    T = {"frames": frames}
    D = {"drawn": {}}
    rep = tr.apply(T, D, _make_rows(extra))
    assert rep["applied"] is True
    assert rep["tracks"] == [40]
    assert rep["boxes"] == 6
    by_tf = {(fr["win_frame"], fr["tracks"][0]["track_id"]): fr["tracks"][0]["team"] for fr in T["frames"]}
    assert all(by_tf[(fi, 40)] == "B" for fi in range(100, 116))
    # Track 50's home-kit run must stay A
    assert all(by_tf[(fi, 50)] == "A" for fi in range(216, 226))


def test_named_tam_segment_is_hard_wall():
    frames = []
    extra = []
    for fi in range(100, 106):
        frames.append({"win_frame": fi, "tracks": [_box(10, 10, "A")]})
        extra.append([fi, 10, 0, 0, 85, 2, 0, 80, 1, 0, 60, 20, 5])
    for fi in range(106, 112):
        frames.append({"win_frame": fi, "tracks": [_box(11, 10, "B")]})
        extra.append([fi, 11, 1, 0, 85, 2, 0, 80, 1, 0, 60, 20, 5])
    for fi in range(112, 118):
        frames.append({"win_frame": fi, "tracks": [_box(12, 10, "A", named=True)]})
        extra.append([fi, 12, 0, 0, 85, 2, 0, 80, 1, 0, 60, 20, 5])
    T = {"frames": frames}
    D = {"drawn": {(fi, 12): ("13", "piece_confirmed") for fi in range(112, 118)}}
    rep = tr.apply(T, D, _make_rows(extra))
    assert rep["boxes"] == 6
    assert all(fr["tracks"][0]["team"] == "B" for fr in T["frames"][:12])
    assert all(fr["tracks"][0]["team"] == "A" for fr in T["frames"][12:])


def test_does_not_join_across_long_gap_or_jump():
    frames = []
    extra = []
    for fi in range(100, 106):
        frames.append({"win_frame": fi, "tracks": [_box(10, 10, "A", x=100)]})
        extra.append([fi, 10, 0, 0, 85, 2, 0, 80, 1, 0, 60, 20, 5])
    for fi in range(156, 162):
        frames.append({"win_frame": fi, "tracks": [_box(11, 10, "B", x=100)]})
        extra.append([fi, 11, 1, 0, 85, 2, 0, 80, 1, 0, 60, 20, 5])
    T = {"frames": frames}
    D = {"drawn": {}}
    rep = tr.apply(T, D, _make_rows(extra))
    assert rep["boxes"] == 0
    assert T["frames"][0]["tracks"][0]["team"] == "A"


def test_sock_guard_fails_closed():
    assert hkh.white_shirt_pink_socks(None, (20, 6)) is True
    assert hkh.white_shirt_pink_socks((3, 4), None) is True
    assert hkh.white_shirt_pink_socks(None, None) is True
    assert hkh.white_shirt_pink_socks((3, 4), (20, 6)) is True
    assert hkh.white_shirt_pink_socks((10, -15), (4, -10)) is False


def test_restart_requires_away_evidence_and_rejects_sparse_home_or_mislabelled_pred():
    fixture = {
        "home": {"team": "Tam", "shirt": "royal blue"},
        "away": {"team": "Del Norte", "shirt": "white", "socks": "pink"},
        "source": "test",
    }
    away_seed = hkh.away_seed_from_fixture(fixture)
    assert away_seed is not None

    # Case 1: valid away restart with only 2 readable away samples -> moves to B
    frames = [{"win_frame": fi, "tracks": [_box(10, 10, "B")]} for fi in range(100, 106)]
    frames += [{"win_frame": fi, "tracks": [_box(20, 99, "A")]} for fi in range(106, 110)]
    extra = [[fi, 10, 1, 0, 85, 2, 0, 80, 1, 0, 60, 22, 4] for fi in range(100, 106)]
    extra += [[fi, 20, 0, 0, 85, 3, 0, 80, 1, 0, 60, 20, 3] for fi in (106, 107)]
    T = {"frames": frames}
    rep = tr.apply(T, {"drawn": {}}, _make_rows(extra), away_seed=away_seed)
    assert rep["restart"]["restarts"] == 1
    assert rep["restart"]["boxes"] == 4
    assert all(fr["tracks"][0]["team"] == "B" for fr in T["frames"][6:])

    # Case 2: sparse 1-sample home restart -> MUST stay A
    frames2 = [{"win_frame": fi, "tracks": [_box(10, 10, "B")]} for fi in range(100, 106)]
    frames2 += [{"win_frame": fi, "tracks": [_box(21, 98, "A")]} for fi in range(106, 108)]
    extra2 = [[fi, 10, 1, 0, 85, 2, 0, 80, 1, 0, 60, 22, 4] for fi in range(100, 106)]
    extra2 += [[106, 21, 0, 0, 50, 11, -12, 40, 11, -25, 40, 4, -14]]
    T2 = {"frames": frames2}
    rep2 = tr.apply(T2, {"drawn": {}}, _make_rows(extra2), away_seed=away_seed)
    assert rep2["restart"]["restarts"] == 0
    assert all(fr["tracks"][0]["team"] == "A" for fr in T2["frames"][6:])

    # Case 3: 0-sample restart -> MUST stay A (do not blindly flip occluded Tam player)
    frames3 = [{"win_frame": fi, "tracks": [_box(10, 10, "B")]} for fi in range(100, 106)]
    frames3 += [{"win_frame": fi, "tracks": [_box(22, 97, "A")]} for fi in range(106, 112)]
    extra3 = [[fi, 10, 1, 0, 85, 2, 0, 80, 1, 0, 60, 22, 4] for fi in range(100, 106)]
    T3 = {"frames": frames3}
    rep3 = tr.apply(T3, {"drawn": {}}, _make_rows(extra3), away_seed=away_seed)
    assert rep3["restart"]["restarts"] == 0
    assert all(fr["tracks"][0]["team"] == "A" for fr in T3["frames"][6:])

    # Case 4: mislabelled B predecessor (actually home kit) -> MUST stay A
    frames4 = [{"win_frame": fi, "tracks": [_box(10, 10, "B")]} for fi in range(100, 106)]
    frames4 += [{"win_frame": fi, "tracks": [_box(23, 96, "A")]} for fi in range(106, 110)]
    extra4 = [[fi, 10, 1, 0, 50, 11, -12, 40, 11, -25, 40, 4, -14] for fi in range(100, 106)]
    extra4 += [[fi, 23, 0, 0, 85, 3, 0, 80, 1, 0, 60, 20, 3] for fi in (106, 107)]
    T4 = {"frames": frames4}
    rep4 = tr.apply(T4, {"drawn": {}}, _make_rows(extra4), away_seed=away_seed)
    assert rep4["restart"]["restarts"] == 0
    assert all(fr["tracks"][0]["team"] == "A" for fr in T4["frames"][6:])
