import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crossing_correction as cc
import regression_cases as rc
import lost_name_carry as lost

BLUE = np.array([[150, 0, 0], [130, 2, -22], [120, 6, 10]], float)
PINK = np.array([[150, 30, 30], [130, 28, 18], [120, 30, 30]], float)
ROSTER = {"4", "13", "14", "20"}


def scenario(same_track=False, ambiguous=False, weak=False, later_crossing=False):
    """Track 11 loses #13 at a crossing; track 22 (or 11 itself) continues with its appearance."""
    frames, features = [], {}
    source_app = BLUE if not weak else PINK
    for f in range(160):
        near = 48 <= f <= 52
        a = [100, 100, 140, 200]
        b = [105, 100, 145, 200] if near else [400, 100, 440, 200]
        ts = [dict(track_id=11, bbox=a, team="A", conf=.9),
              dict(track_id=22, bbox=b, team="A", conf=.9)]
        if later_crossing:
            c = [405, 100, 445, 200] if 100 <= f <= 103 else [900, 100, 940, 200]
            ts.append(dict(track_id=33, bbox=c, team="A", conf=.9))
        frames.append(dict(win_frame=f, tracks=ts))
        features[(f, 11)] = (BLUE if f <= 50 else (source_app if same_track else PINK)).copy()
        features[(f, 22)] = (source_app if not same_track or ambiguous else PINK).copy()
        if same_track and ambiguous:
            features[(f, 22)] = BLUE.copy()
        if later_crossing:
            features[(f, 33)] = PINK.copy()
    geo = cc.Geometry(frames)
    cache = dict(
        events=geo.events, features=features,
        model=dict(scale=np.full((3, 3), 2.0).tolist(), chroma_only=True, distinct=2.5, threshold=4.0),
        boxes={(f["win_frame"], t["track_id"]): (t["team"], t["conf"], False, tuple(t["bbox"]))
               for f in frames for t in f["tracks"]})
    pieces = []

    def add(tid, lo, hi):
        pieces.append(dict(tid=tid, start=lo, end=hi - 1, frames=list(range(lo, hi))))

    add(11, 0, 51)
    add(11, 51, 160)
    add(22, 0, 160)
    if later_crossing:
        add(33, 0, 160)
    drawn = {(f, 11): ("13", "piece_confirmed") for f in range(51)}
    if later_crossing:
        drawn.update({(f, 33): ("20", "piece_confirmed") for f in range(90, 160)})
    data = dict(drawn=drawn, pieces=pieces,
                piece_of={(p["tid"], f): i for i, p in enumerate(pieces) for f in p["frames"]},
                names={0: "13"}, split_log=[])
    return data, cache


def build(data, cache, reads=None, base=None, blocked=()):
    return lost.build_carries(data, base if base is not None else dict(drawn={}), cache,
                              reads or {}, ROSTER, kit_blocked=blocked)


def read(reads, tid, frames, number):
    for f in frames:
        reads.setdefault(f"{f}:{tid}", dict(reads=[]))["reads"].append([number, .95])


def test_carries_lost_name_to_matching_player_only():
    data, cache = scenario()
    lookup = build(data, cache)
    assert [(c["tid"], c["name"]) for c in lookup["carries"]] == [(22, "13")]
    out, report = lost.apply_carries(data, lookup)
    assert all(cc.label_of(out["drawn"].get((f, 22))) == "13" for f in range(51, 160))
    assert all(cc.label_of(out["drawn"].get((f, 11))) is None for f in range(51, 160))
    assert all(cc.label_of(out["drawn"].get((f, 11))) == "13" for f in range(51))
    assert report["carried_frames"] == 109
    assert (51, 22) not in data["drawn"]


@pytest.mark.parametrize("kwargs,reason", [
    (dict(same_track=True, ambiguous=True), "ambiguous candidates"),
    (dict(weak=True), "weak appearance match"),
])
def test_does_not_carry_ambiguous_or_weak_match(kwargs, reason):
    data, cache = scenario(**kwargs)
    lookup = build(data, cache)
    assert lookup["carries"] == []
    assert lookup["rejected"].get(reason) == 1


@pytest.mark.parametrize("conflicting", [
    [(90, "20"), (91, "20")],   # full conflicting numbers, even when tied with supporting reads
    [(140, "20")],              # one conflicting full number late in the receiving piece
    [(90, "9"), (91, "9")],     # repeated conflicting single digit
])
def test_conflicting_reads_veto_carry(conflicting):
    data, cache = scenario()
    reads = {}
    read(reads, 22, [60, 70], "13")
    for f, n in conflicting:
        read(reads, 22, [f], n)
    lookup = build(data, cache, reads)
    assert lookup["carries"] == []
    assert lookup["rejected"].get("conflicting jersey reads") == 1


def test_supporting_and_partial_reads_allow_carry():
    data, cache = scenario()
    reads = {}
    read(reads, 22, [60, 70], "13")
    read(reads, 22, [80], "3")
    assert len(build(data, cache, reads)["carries"]) == 1


@pytest.mark.parametrize("kind", ["number", "read_switch", "appearance"])
def test_does_not_carry_across_existing_identity_split(kind):
    data, cache = scenario(same_track=True)
    assert [c["tid"] for c in build(data, cache)["carries"]] == [11]
    data["split_log"] = [dict(tid=11, cuts=[dict(frame=51, kinds=[kind])])]
    lookup = build(data, cache)
    assert lookup["carries"] == []
    assert lookup["rejected"].get("existing identity split") == 1


def test_carry_stops_at_later_crossing_with_another_named_player():
    data, cache = scenario(later_crossing=True)
    lookup = build(data, cache)
    carry = next(c for c in lookup["carries"] if c["tid"] == 22)
    assert carry["frames"] == list(range(51, 100))


@pytest.mark.parametrize("existing,reason", [("14", "best candidate already named")])
def test_does_not_overwrite_existing_name(existing, reason):
    data, cache = scenario()
    data["drawn"][(120, 22)] = (existing, "piece_confirmed")
    lookup = build(data, cache)
    assert lookup["carries"] == []
    assert lookup["rejected"].get(reason) == 1


def test_respects_kit_gate_and_explicit_removals():
    data, cache = scenario()
    assert build(data, cache, blocked={(60, 22)})["carries"] == []
    lookup = build(data, cache, base=dict(drawn={(60, 22): None}))
    assert 60 not in lookup["carries"][0]["frames"]
    assert 61 in lookup["carries"][0]["frames"]


def test_never_draws_same_name_twice():
    data, cache = scenario()
    for f in range(120, 160):
        data["drawn"][(f, 11)] = ("13", "piece_confirmed")
    out, _ = lost.apply_carries(data, build(data, cache))
    for f in range(160):
        shown = [t for t in (11, 22) if cc.label_of(out["drawn"].get((f, t))) == "13"]
        assert len(shown) <= 1


def test_runtime_refuses_stale_lookup():
    data, cache = scenario()
    lookup = build(data, cache)
    data["drawn"][(10, 22)] = ("14", "piece_confirmed")
    with pytest.raises(ValueError, match="does not match"):
        lost.apply_carries(data, lookup)


def p13_regression(change=None):
    cases = rc.load_cases()
    case = next(c for c in cases["cases"] if c["id"] == "game_b_0020_p13_lost_name_carried")
    frames, drawn = [], {}
    for f in range(600, 750):
        p13 = 1 if f <= 646 else 9
        other = 9 if f <= 646 else 1
        frames.append(dict(win_frame=f, tracks=[
            dict(track_id=p13, team="A", conf=.9, bbox=[0, 0, 40, 100]),
            dict(track_id=other, team="A", conf=.9, bbox=[200, 0, 240, 100])]))
        drawn[(f, p13)] = ("13", "x")
    if change:
        change(drawn)
    return rc.score_cases(dict(cases=[case]), drawn, rc.index_tracks(dict(frames=frames)))[0]


def test_game_b_p13_regression_case():
    assert p13_regression()["status"] == "pass"
    bare = p13_regression(lambda d: d.pop((700, 9)))
    assert bare["status"] != "pass"
    wrong = p13_regression(lambda d: d.update({(700, 1): ("13", "x")}))
    assert wrong["status"] != "pass"
    before = p13_regression(lambda d: d.pop((620, 1)))
    assert before["status"] != "pass"
