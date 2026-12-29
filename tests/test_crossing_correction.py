import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crossing_correction as cc


BLUE = np.array([[150, 0, 0], [130, 2, -22], [120, 6, 10]], float)
PINK = np.array([[150, 14, 14], [130, 8, -3], [120, 6, 10]], float)
ROSTER = {"4", "13", "14", "20"}


def scenario(crossing=True, switch=True):
    frames = []
    features = {}
    for f in range(100):
        near = crossing and 48 <= f <= 52
        a = [100, 100, 140, 200]
        b = [105, 100, 145, 200] if near else [400, 100, 440, 200]
        frames.append(dict(win_frame=f, tracks=[
            dict(track_id=1, bbox=a, team="A", conf=.9),
            dict(track_id=2, bbox=b, team="A", conf=.9),
        ]))
        if near and switch:
            continue
        features[(f, 1)] = (PINK if switch and f > 50 else BLUE).copy()
        features[(f, 2)] = (BLUE if switch and f > 50 else PINK).copy()
    geo = cc.Geometry(frames)
    model = dict(scale=np.full((3, 3), 2.0).tolist(), chroma_only=True,
                 distinct=2.5, threshold=4.0)
    boxes = {(f["win_frame"], t["track_id"]): (t["team"], t["conf"], False, tuple(t["bbox"]))
             for f in frames for t in f["tracks"]}
    cache = dict(events=geo.events, features=features, boxes=boxes, model=model)
    pieces = [dict(tid=t, start=0, end=99, frames=list(range(100))) for t in (1, 2)]
    data = dict(
        drawn={(f, 1): ("13", "piece_confirmed") for f in range(100)},
        pieces=pieces,
        piece_of={(t, f): i for i, t in enumerate((1, 2)) for f in range(100)},
        names={0: "13", 1: None},
        split_log=[],
        clean_support={0: {"13": 3}, 1: {}},
        reasons={},
    )
    return data, cache


def add_reads(reads, tid, frames, number, confidence=.95):
    for f in frames:
        reads[f"{f}:{tid}"] = dict(reads=[[number, confidence]])


def labels(data, tid):
    return [cc.label_of(data["drawn"].get((f, tid))) for f in range(100)]


def assert_unique(data):
    counts = Counter((f, cc.label_of(v)) for (f, _), v in data["drawn"].items() if v is not None)
    assert all(n == 1 for n in counts.values())


def test_appearance_flip_splits_at_crossing_and_drops_carried_name():
    data, cache = scenario()
    reads = {}
    add_reads(reads, 1, [5, 15, 25], "13")
    out, report = cc.correct(data, cache, reads, ROSTER, mode="appearance")
    assert report["splits"] == 2  # both players in this crossing changed appearance
    cut = next(c["frame"] for c in report["cuts"] if c["tid"] == 1)
    assert 48 <= cut <= 53
    assert labels(out, 1)[:cut] == ["13"] * cut
    assert labels(out, 1)[cut:] == [None] * (100 - cut)
    assert_unique(out)


def test_appearance_change_away_from_crossing_is_left_alone():
    data, cache = scenario(crossing=False)
    reads = {}
    add_reads(reads, 1, [5, 15, 25], "13")
    out, report = cc.correct(data, cache, reads, ROSTER, mode="appearance")
    assert report["splits"] == 0
    assert out["drawn"] == data["drawn"]


def test_stable_appearance_through_crossing_is_left_alone():
    data, cache = scenario(switch=False)
    out, report = cc.correct(data, cache, {}, ROSTER, mode="appearance")
    assert report["splits"] == 0
    assert out["drawn"] == data["drawn"]


def test_other_team_overlap_is_not_a_same_team_crossing():
    _, cache = scenario()
    frames = []
    for f in range(5):
        frames.append(dict(win_frame=f, tracks=[
            dict(track_id=1, bbox=[0, 0, 40, 100], team="A", conf=.9),
            dict(track_id=2, bbox=[0, 0, 40, 100], team="B", conf=.9),
        ]))
    assert cc.Geometry(frames).events == []


def test_threshold_comes_from_within_player_variation():
    small = [(BLUE, BLUE + np.array([0, .2, 0])) for _ in range(20)]
    large = [(BLUE, BLUE + np.array([0, 8, 8])) for _ in range(20)]
    a = cc.calibrate(small)
    b = cc.calibrate(large)
    assert b["scale"][0][1] > a["scale"][0][1]
    assert cc.calibrate([])["n_pairs"] == 0


def test_read_switch_uses_crossing_and_names_each_side():
    data, cache = scenario()
    reads = {}
    add_reads(reads, 1, [5, 15, 25], "13")
    add_reads(reads, 1, [30], "20")  # isolated misread
    add_reads(reads, 1, [40], "13")
    add_reads(reads, 1, [70, 80, 90], "14")
    out, report = cc.correct(data, cache, reads, ROSTER, mode="reads")
    assert report["splits"] == 1
    cut = report["cuts"][0]
    assert cut["location"] == "crossing"
    f = cut["frame"]
    assert 48 <= f <= 52
    assert labels(out, 1)[:f] == ["13"] * f
    assert labels(out, 1)[f:] == ["14"] * (100 - f)


def test_read_switch_falls_back_to_midpoint():
    data, cache = scenario(crossing=False)
    reads = {}
    add_reads(reads, 1, [5, 15, 30], "13")
    add_reads(reads, 1, [70, 80, 90], "14")
    _, report = cc.correct(data, cache, reads, ROSTER, mode="reads")
    assert report["cuts"][0]["location"] == "midpoint"
    assert report["cuts"][0]["frame"] == 51


def test_short_or_partial_reads_do_not_switch():
    data, cache = scenario()
    reads = {}
    add_reads(reads, 1, [5, 15, 25], "13")
    add_reads(reads, 1, [70, 71], "14")
    add_reads(reads, 1, [75, 80, 85, 90], "4")  # no validated lone-digit geometry
    out, report = cc.correct(data, cache, reads, ROSTER, mode="reads")
    assert report["splits"] == 0
    assert out["drawn"] == data["drawn"]
    assert "4" not in labels(out, 1)


def test_conflicting_tracks_reassign_name_from_crossing():
    data, cache = scenario()
    reads = {}
    add_reads(reads, 1, [5, 15, 25], "13")
    add_reads(reads, 1, [60, 70, 80], "14")
    add_reads(reads, 2, [62, 72, 82], "13")
    out, report = cc.correct(data, cache, reads, ROSTER, mode="reads")
    assert report["pairwise_conflicts"] == 1
    cut = report["reassignments"][0]["cut"]
    assert 48 <= cut <= 52
    assert labels(out, 1)[:cut] == ["13"] * cut
    assert labels(out, 1)[cut:] == ["14"] * (100 - cut)
    assert labels(out, 2)[cut:] == ["13"] * (100 - cut)
    assert_unique(out)


def test_reassignment_does_not_merge_opposite_team_tracks():
    data, cache = scenario(crossing=False)
    reads = {}
    add_reads(reads, 1, [5, 15, 25], "13")
    add_reads(reads, 1, [60, 70, 80], "14")
    add_reads(reads, 2, [62, 72, 82], "13")
    out, _ = cc.correct(data, cache, reads, ROSTER, mode="both")
    assert_unique(out)


def test_existing_team_gate_removal_is_preserved():
    data, cache = scenario()
    data["drawn"][(10, 1)] = None
    reads = {}
    add_reads(reads, 1, [5, 15, 25], "13")
    out, _ = cc.correct(data, cache, reads, ROSTER, mode="appearance")
    assert out["drawn"][(10, 1)] is None


def test_partner_already_similar_before_crossing_does_not_remove_name():
    data, cache = scenario()
    partner_before = BLUE.copy()
    partner_before[:, 1:] += 1.0
    for f in range(48):
        cache["features"][(f, 2)] = partner_before.copy()
    for f in range(53, 100):
        cache["features"][(f, 2)] = BLUE.copy()
        cache["features"][(f, 1)] = BLUE + np.array([0, 7, 7])
    reads = {}
    add_reads(reads, 1, [5, 15, 25], "13")
    out, report = cc.correct(data, cache, reads, ROSTER, mode="appearance")
    assert not any(c["tid"] == 1 for c in report["cuts"])
    assert labels(out, 1) == ["13"] * 100


def test_split_does_not_create_new_single_digit_names():
    data, cache = scenario()
    data["drawn"] = {}
    data["names"] = {0: None, 1: None}
    reads = {}
    add_reads(reads, 1, [5, 15, 25], "4")
    add_reads(reads, 1, [70, 80, 90], "14")
    single = {(f, 1, "4") for f in [5, 15, 25]}
    out, report = cc.correct(data, cache, reads, ROSTER, mode="reads", single=single)
    assert report["splits"] == 1
    cut = report["cuts"][0]["frame"]
    assert labels(out, 1)[:cut] == [None] * cut
    assert labels(out, 1)[cut:] == ["14"] * (100 - cut)
    assert_unique(out)


def test_split_keeps_existing_single_digit_name():
    data, cache = scenario()
    data["drawn"] = {(f, 1): ("4", "single_digit_clean") for f in range(100)}
    data["names"][0] = "4"
    reads = {}
    add_reads(reads, 1, [5, 15, 25], "4")
    add_reads(reads, 1, [70, 80, 90], "14")
    single = {(f, 1, "4") for f in [5, 15, 25]}
    out, report = cc.correct(data, cache, reads, ROSTER, mode="reads", single=single)
    cut = report["cuts"][0]["frame"]
    assert labels(out, 1)[:cut] == ["4"] * cut
    assert labels(out, 1)[cut:] == ["14"] * (100 - cut)

def test_offline_lookup_matches_direct_correction():
    import pickle

    for crossing, numbers in [(True, ("13", "14")), (False, ("13", "14")), (True, ("13", "13"))]:
        data, cache = scenario(crossing=crossing)
        reads = {}
        add_reads(reads, 1, [5, 15, 25], numbers[0])
        add_reads(reads, 1, [70, 80, 90], numbers[1])
        add_reads(reads, 2, [62, 72, 82], "13")
        lookup = cc.build_lookup(data, cache, reads, ROSTER)
        # Load back through pickle as the timed stage does; the cache holds only plain data.
        lookup = pickle.loads(pickle.dumps(lookup))
        assert "features" not in lookup
        for mode in ("appearance", "reads", "both"):
            direct = cc.correct(data, cache, reads, ROSTER, mode=mode)
            cached = cc.correct(data, lookup, reads, ROSTER, mode=mode)
            assert pickle.dumps(direct) == pickle.dumps(cached)
            assert_unique(cached[0])


def test_offline_lookup_rejects_different_pieces():
    import pytest

    data, cache = scenario()
    lookup = cc.build_lookup(data, cache, {}, ROSTER)
    data["pieces"] = data["pieces"][:1]
    with pytest.raises(ValueError, match="rebuild the offline cache"):
        cc.correct(data, lookup, {}, ROSTER)
