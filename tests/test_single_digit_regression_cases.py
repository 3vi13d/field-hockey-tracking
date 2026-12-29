
import copy
import json
import pickle
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import regression_cases as rc
import pre_delivery_qa_gate_v6 as gate

GAMES = json.loads((ROOT / "configs/qa_v6_games.json").read_text())["games"]
EXPECTED = {
    "game_a": {"1", "2", "4", "5", "8"},
        "game_b": {"2", "3", "4", "9"},
}
PENDING = {
    "game_a": set(),
    "game_b": set(),
}


def load(gid):
    reg = GAMES[gid]["regression"]
    return rc.load_cases(ROOT / reg.get("extra_cases", reg.get("cases")))


def new_cases(gid):
    return [c for c in load(gid)["cases"] if "_single_digit_" in c["id"]]


def synthetic(cases):
    frames, drawn = {}, {}
    for c in cases:
        for k in c["checks"]:
            tid = k["track_ids"][0]
            truth = k.get("expect_number", k.get("truth_number", c.get("player_number")))
            for fs, box in k["reference_boxes"].items():
                fi = int(fs)
                row = frames.setdefault(fi, {})
                # Different original tracks can share an id at different times only.
                row[tid] = dict(track_id=tid, bbox=list(box), team="A", conf=0.9)
                drawn[(fi, tid)] = (truth, "test")
    return dict(frames=[dict(win_frame=f, tracks=list(r.values())) for f, r in sorted(frames.items())]), drawn


def score(c, tracks, drawn):
    return rc.score_cases(dict(cases=[c]), drawn, rc.index_tracks(tracks))[0]["status"]


@pytest.mark.parametrize("gid", EXPECTED)
def test_coverage_and_provenance(gid):
    doc = load(gid)
    ids = [c["id"] for c in doc["cases"]]
    assert len(ids) == len(set(ids))
    cs = new_cases(gid)
    positive = [c for c in cs if any("expect_number" in k for k in c["checks"])]
    assert {c["player_number"] for c in positive} == EXPECTED[gid]
    for c in cs:
        assert bool(c.get("to_confirm")) == (c.get("player_number") in PENDING[gid])
        assert c["source"]
        if c.get("to_confirm"):
            assert c["source"].startswith("Pipeline reads:")
        else:
            assert c["source"].startswith("the owner")
    assert [(x["number"], x["name"]) for x in doc["no_usable_moment"]] == [("6", "#6")]
    t, d = synthetic(cs)
    assert all(r["status"] == "pass" for r in rc.score_cases(dict(cases=cs), d, rc.index_tracks(t)))


@pytest.mark.parametrize("gid", EXPECTED)
def test_positive_requires_correct_name_on_every_visible_frame(gid):
    for c in new_cases(gid):
        k = c["checks"][0]
        if "expect_number" not in k:
            continue
        t, d = synthetic([c])
        fi = k["ref_frame"]
        tid = k["track_ids"][0]
        row = next(f for f in t["frames"] if f["win_frame"] == fi)

        # The correct name on another player does not pass.
        d2 = dict(d)
        d2[(fi, tid)] = None
        d2[(fi, 99999)] = (k["expect_number"], "test")
        t2 = copy.deepcopy(t)
        next(f for f in t2["frames"] if f["win_frame"] == fi)["tracks"].append(
            dict(track_id=99999, bbox=[5000, 5000, 5100, 5200], team="A", conf=0.9))
        assert score(c, t2, d2) != "pass"

        for hidden in [dict(conf=0.1), dict(staff=True), dict(team="B")]:
            t2 = copy.deepcopy(t)
            next(f for f in t2["frames"] if f["win_frame"] == fi)["tracks"][0].update(hidden)
            assert score(c, t2, d) != "pass"

        t2 = copy.deepcopy(t)
        t2["frames"] = [f for f in t2["frames"] if f["win_frame"] != fi]
        assert score(c, t2, d) != "pass"
        assert score(c, dict(frames=[]), d) == "absent"

        # Renumbered track at the same location still matches.
        t2 = copy.deepcopy(t)
        d2 = {}
        for f in t2["frames"]:
            for tr in f["tracks"]:
                old = tr["track_id"]
                tr["track_id"] = 88888
                d2[(f["win_frame"], 88888)] = d[(f["win_frame"], old)]
        assert score(c, t2, d2) == "pass"

        # The original track id on a different location does not match.
        t2 = copy.deepcopy(t)
        next(f for f in t2["frames"] if f["win_frame"] == fi)["tracks"][0]["bbox"] = [5000, 5000, 5100, 5200]
        assert score(c, t2, d) != "pass"

        t2 = copy.deepcopy(t)
        next(f for f in t2["frames"] if f["win_frame"] == fi)["tracks"].append(dict(row["tracks"][0], track_id=77777))
        d2 = dict(d)
        d2[(fi, 77777)] = ("14", "test")
        assert score(c, t2, d2) != "pass"


@pytest.mark.parametrize("gid", EXPECTED)
def test_confusion_cases_detect_both_directions(gid):
    cs = {c["id"]: c for c in new_cases(gid)}
    g = gid
    for n in EXPECTED[gid]:
        c = next(c for c in cs.values() if c["id"].endswith("_confusion") and c["player_number"] == n)
        t, d = synthetic([c])
        for k in c["checks"]:
            fi = k["ref_frame"]
            wrong = ["10", "11", "13", "14", "20", "21", "22", "24"] if k.get("forbid_double_digit") else [n]
            for bad in wrong:
                d2 = dict(d)
                d2[(fi, k["track_ids"][0])] = (bad, "test")
                assert score(c, t, d2) != "pass", (c["id"], k["id"], bad)
        d3 = {key: (None, "test") for key in d}
        assert score(c, t, d3) == "pass"
        assert score(c, dict(frames=[]), {}) == "absent"

    reverse = {
        "14": ["4"], "11": ["1"], "13": ["1"], "21": ["1"],
        "20": ["2"], "22": ["2"],
    }
    if g == "game_b":
        reverse["24"] = ["2"]
    for number, singles in reverse.items():
        c = cs[f"{g}_single_digit_not_on_{number}"]
        t, d = synthetic([c])
        k = c["checks"][0]
        for single in singles:
            d2 = dict(d)
            d2[(k["ref_frame"], k["track_ids"][0])] = (single, "test")
            assert score(c, t, d2) != "pass"


@pytest.mark.parametrize("gid", EXPECTED)
def test_gate_reports_unconfirmed_cases_without_failing(gid, tmp_path):
    cs = new_cases(gid)
    t, good = synthetic(cs)
    (tmp_path / "ground_truth").mkdir()
    (tmp_path / "ground_truth/identity_gt.json").write_text(json.dumps(dict(identity=[])))

    def save(name, obj):
        p = tmp_path / name
        if name.endswith(".pkl"):
            p.write_bytes(pickle.dumps(obj))
        else:
            p.write_text(json.dumps(obj))
        return str(p)

    base = save("base.pkl", good)
    tracks = save("tracks.json", t)
    reg = dict(GAMES[gid]["regression"], base_drawn=base, base_tracks=tracks)
    game = dict(regression=reg, promotion_record=None)

    # Use a standalone case file so the existing game B cases do not affect this test.
    game_b_file = save("rc.json", dict(cases=cs))

    def run(drawn):
        path = save("now.pkl", drawn)
        return gate.regression_check(gid, game, str(tmp_path), path, tracks, None, None, None,
                                     game_b_file if gid == "game_b" else None, t)

    assert run(good)["status"] == "PASS"

    def break_case(drawn, c):
        out = dict(drawn)
        k = c["checks"][0]
        fi, tid = k["ref_frame"], k["track_ids"][0]
        out[(fi, tid)] = ("23", "test")
        return out

    # No current case awaits confirmation; mark one only in this temporary gate input.
    pending = next(c for c in cs if "expect_number" in c["checks"][0])
    pending["to_confirm"] = True
    if gid == "game_b":
        save("rc.json", dict(cases=cs))
    else:
        extra = tmp_path / "game_a_pending.json"
        doc = copy.deepcopy(load(gid))
        doc["cases"] = cs
        extra.write_text(json.dumps(doc))
        reg["extra_cases"] = str(extra)
    # Leave only this player unnamed: the positive case fails, while no forbidden name is drawn.
    unnamed = dict(good)
    k = pending["checks"][0]
    unnamed[(k["ref_frame"], k["track_ids"][0])] = (None, "test")
    rep = run(unnamed)
    assert rep["status"] == "PASS"
    reported = {r["id"]: r["status"] for r in rep["to_confirm"]}
    assert reported[pending["id"]] in ("partial", "fail")
    assert pending["id"] not in rep["not_passing"]

    # Restoring confirmation makes the same regression fail the gate.
    pending["to_confirm"] = False
    if gid == "game_b":
        save("rc.json", dict(cases=cs))
    else:
        reg["extra_cases"] = GAMES[gid]["regression"]["extra_cases"]

    confirmed = pending
    rep = run(break_case(good, confirmed))
    assert rep["status"] == "FAIL"
    assert confirmed["id"] in [w["id"] for w in rep["worse_than_base"]]


@pytest.mark.parametrize("content", [None, "{}", '{"game_id": "game_b", "cases": [{}]}'])
def test_game_a_gate_fails_when_extra_cases_are_missing_or_invalid(tmp_path, monkeypatch, content):
    (tmp_path / "ground_truth").mkdir()
    (tmp_path / "ground_truth/identity_gt.json").write_text(json.dumps(dict(identity=[])))
    d = tmp_path / "d.pkl"
    d.write_bytes(pickle.dumps({(0, 1): ("2", "test")}))
    t = dict(frames=[dict(win_frame=0, tracks=[dict(track_id=1, bbox=[0, 0, 10, 10], team="A")])])
    tp = tmp_path / "t.json"
    tp.write_text(json.dumps(t))
    extra = tmp_path / "extra.json"
    if content is not None:
        extra.write_text(content)
    game = dict(regression=dict(kind="game_a_corrections", identity_gt="ground_truth/identity_gt.json",
                                base_drawn=str(d), base_tracks=str(tp),
                                extra_cases=str(extra)))
    monkeypatch.setattr(gate, "HERE", tmp_path / "src")
    rep = gate.regression_check("game_a", game, str(tmp_path), str(d), str(tp), None, None, None, None, t)
    assert rep["status"] == "FAIL"
    assert "extra regression cases" in rep["reason"]


def test_game_a_confirmed_players_count_in_gate():
    cs = {c["id"]: c for c in new_cases("game_a")}
    for number, name, tid in [("1", "p1", 351), ("8", "p8", 965)]:
        for suffix in ["", "_confusion"]:
            c = cs[f"game_a_single_digit_{number}_{name}{suffix}"]
            assert c["to_confirm"] is False
            assert c["source"] == "the owner confirmed 28 Dec 2026"
            assert c["checks"][0]["track_ids"] == [tid]
    assert "v6.16d marks track 351 as staff (known bug)" in cs["game_a_single_digit_1_p1"]["note"]


@pytest.mark.parametrize("cid,tid,frames", [
    ("game_b_single_digit_t1763_never_1", 1763, {"t1763_never_1": [12590, 12615]}),
    ("game_b_single_digit_t543_never_7", 543, {"t543_never_7": [15899, 15930]}),
    ("game_b_single_digit_t84_seg_056_058_switch", 84, {
        "seg_056_t84_never_24": [2681, 2882],
        "seg_058_t84_never_17": [3069, 3175],
    }),
])
def test_game_b_ed_negative_cases(cid, tid, frames):
    cs = {c["id"]: c for c in load("game_b")["cases"]}
    for name in ["1_p1", "7_p7"]:
        assert f"game_b_single_digit_{name}" not in cs
        assert f"game_b_single_digit_{name}_confusion" not in cs
    c = cs[cid]
    assert c["to_confirm"] is False
    assert c["source"].startswith("the owner")
    t, d = synthetic([c])
    assert score(c, t, d) == "pass"
    expected = {
        "t1763_never_1": "1",
        "t543_never_7": "7",
        "seg_056_t84_never_24": "24",
        "seg_058_t84_never_17": "17",
    }
    assert {k["id"]: k["frames"] for k in c["checks"]} == frames
    for k in c["checks"]:
        assert k["track_ids"] == [tid]
        for fi in (k["frames"][0], k["frames"][1]):
            bad = dict(d)
            bad[(fi, tid)] = (expected[k["id"]], "test")
            assert score(c, t, bad) != "pass"

    # The correct identities on either side of the switch are allowed.
    if tid == 84:
        allowed = {key: (("17" if key[0] <= 2882 else "24"), "test") for key in d}
        assert score(c, t, allowed) == "pass"
