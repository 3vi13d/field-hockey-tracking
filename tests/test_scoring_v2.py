import contextlib
import io
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
import regression_cases as v1  # noqa: E402
import regression_cases_v2 as v2  # noqa: E402


def _setup(tmp_path, monkeypatch, splits):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ground_truth").mkdir()
    (tmp_path / "v5").mkdir()
    files = {
        "ground_truth/eval_v6_0_segment_labels.json": dict(labels={"seg_example_a": dict(
            shirt_number=None, unreadable=True, team_a_outfield=True, one_person=False)}),
        "ground_truth/eval_v6_0_segments.json": dict(segments=[dict(id="seg_example_a", track_id=101, start=0, end=9)]),
        "ground_truth/eval_v6_0_segment_label_corrections_20261229_000000.json": splits,
        "ground_truth/identity_gt.json": dict(identity=[]),
        "v5/tracks_cleaned_v5.json": dict(frames=[dict(win_frame=f, tracks=[dict(track_id=101, team="A")])
                                                  for f in range(10)]),
    }
    for name, value in files.items():
        (tmp_path / name).write_text(json.dumps(value))


def _load(name="score_names_v2.py"):
    path = SRC / name
    g = {"__name__": "sn", "__file__": str(path)}
    with contextlib.redirect_stderr(io.StringIO()):
        exec(compile(path.read_text(), str(path), "exec"), g)
    return g


def _example():
    return json.loads((ROOT / "configs" / "segment_splits.example.json").read_text())


def test_segment_split_is_scored(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, _example())
    g = _load()
    drawn = {(f, 101): ("15", "piece_confirmed") for f in range(5)}
    after = g["score"](drawn)
    assert [r["id"] for r in after["rows"]] == ["seg_example_a1", "seg_example_a2"]
    assert after["precision_num"] == 1 and after["rows"][1]["kind"] == "non_team_a"
    before = g["score"](drawn, use_corrections=False)
    assert [r["id"] for r in before["rows"]] == ["seg_example_a"]
    with pytest.raises(ValueError):
        _load("score_names.py")


def test_legacy_split_key_is_accepted(tmp_path, monkeypatch):
    ex = _example()
    for p in ex["segment_splits"]["seg_example_a"]["subsegments"]:
        p["t" + "am_outfield"] = p.pop("team_a_outfield")
    _setup(tmp_path, monkeypatch, ex)
    assert _load()["LAB"]["seg_example_a1"]["team_a_outfield"] is True


@pytest.mark.parametrize("change", [
    lambda s: s.update(track_id=5),
    lambda s: s["subsegments"][1].update(end=8),
    lambda s: s["subsegments"][0].update(shirt_number=None),
    lambda s: s.update(subsegments=[]),
])
def test_invalid_split_fails(tmp_path, monkeypatch, change):
    ex = _example()
    change(ex["segment_splits"]["seg_example_a"])
    _setup(tmp_path, monkeypatch, ex)
    with pytest.raises(ValueError):
        _load()


BOX = [100, 100, 140, 200]


def _idx(**kw):
    t = dict(track_id=7, team="A", conf=0.0, staff=True, conf_before_staff=0.9, rules_reason="off pitch", bbox=BOX)
    t.update(kw)
    return {f: {7: dict(t)} for f in range(3)}


CASES = dict(cases=[
    dict(id="by_id", frames=[0, 2], checks=[dict(id="c", track_ids=[7], expect_number="22")]),
    dict(id="located", frames=[0, 2], checks=[dict(id="c", expect_number="22",
                                                   reference_boxes={str(f): BOX for f in range(3)})]),
])


def test_off_pitch_hide_counts_as_right():
    idx = _idx()
    assert [r["status"] for r in v2.score_cases(CASES, {}, idx)] == ["pass", "pass"]
    assert [r["status"] for r in v1.score_cases(CASES, {}, idx)] == ["absent", "absent"]


def test_other_hides_do_not_count():
    for idx in (_idx(rules_reason="no kit"), _idx(conf_before_staff=0.1)):
        assert [r["status"] for r in v2.score_cases(CASES, {}, idx)] == ["absent", "absent"]


def test_drawn_wrong_name_still_fails():
    idx = _idx(conf=0.9, staff=False, rules_reason=None)
    drawn = {(f, 7): ("21", "piece_confirmed") for f in range(3)}
    assert [r["status"] for r in v2.score_cases(CASES, drawn, idx)] == ["fail", "fail"]
