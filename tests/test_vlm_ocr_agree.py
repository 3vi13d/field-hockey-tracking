import numpy as np
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import vlm_ocr_agree as voa


def _make_root(tmp_path):
    p = tmp_path / "_pipeline"
    p.mkdir()
    roster = {
        "players": {
            "9": {"first_name": "Sierra", "last_name": "Duncan", "role": "goalkeeper", "team": "home"},
            "20": {"first_name": "Lauren", "last_name": "Test", "role": "outfield", "team": "home"},
            "22": {"first_name": "Chloe", "last_name": "Test", "role": "outfield", "team": "home"},
        },
        "goalkeepers": ["9"],
    }
    (p / "varsity_home_roster.json").write_text(json.dumps(roster))
    return str(tmp_path)


def _make_tracks(tid=10, n_frames=10, other_tid=None):
    frames = []
    for fi in range(n_frames):
        tr = [dict(track_id=tid, bbox=[100, 100, 150, 220], team="A", conf=0.8)]
        if other_tid is not None:
            tr.append(dict(track_id=other_tid, bbox=[400, 100, 450, 220], team="A", conf=0.8))
        frames.append(dict(win_frame=fi, tracks=tr))
    return dict(frames=frames)


def test_agreement_names_piece_and_caches(tmp_path):
    root = _make_root(tmp_path)
    cache_path = str(tmp_path / "cache.json")
    T = _make_tracks(tid=10, n_frames=8)
    D = dict(drawn={})
    raw_reads = {10: [(1, "20", 0.85), (3, "20", 0.82)]}
    calls = []

    def fake_vlm(c):
        calls.append(c["cache_key"])
        return {"number": "20", "confidence": "high", "reason": "clear", "prompt_tokens": 500, "completion_tokens": 20}

    rep1 = voa.apply(T, D, raw_reads, None, root, cache_path=cache_path, game_name="test", vlm_caller=fake_vlm)
    assert rep1["pieces_named"] == 1
    assert rep1["frames_named"] == 8
    assert rep1["api_calls"] == 1
    assert rep1["cache_hits"] == 0
    assert D["drawn"][(0, 10)] == ("20", "vlm_ocr_agree")

    # Second run with same cache makes 0 API calls
    D2 = dict(drawn={})
    rep2 = voa.apply(T, D2, raw_reads, None, root, cache_path=cache_path, game_name="test", vlm_caller=fake_vlm)
    assert rep2["api_calls"] == 0
    assert rep2["cache_hits"] == 1
    assert rep2["frames_named"] == 8
    assert len(calls) == 1


def test_disagreement_and_gk_only_are_rejected(tmp_path):
    root = _make_root(tmp_path)
    T = _make_tracks(tid=10, n_frames=8)
    D = dict(drawn={})
    raw_reads = {10: [(1, "20", 0.85), (2, "9", 0.90)]}

    # VLM says 22, RapidOCR only saw 20 -> reject
    rep = voa.apply(
        T, D, raw_reads, None, root,
        vlm_caller=lambda c: {"number": "22", "confidence": "high", "prompt_tokens": 100, "completion_tokens": 10},
    )
    assert rep["pieces_named"] == 0
    assert len(D["drawn"]) == 0

    # VLM says GK #9 -> rejected because #9 is goalkeeper-only
    rep2 = voa.apply(
        T, D, raw_reads, None, root,
        vlm_caller=lambda c: {"number": "9", "confidence": "high", "prompt_tokens": 100, "completion_tokens": 10},
    )
    assert rep2["pieces_named"] == 0
    assert "9" in rep2["gk_excluded"]


def test_once_per_frame_and_min_reads_respected(tmp_path):
    root = _make_root(tmp_path)
    T = _make_tracks(tid=10, n_frames=8, other_tid=20)
    # Track 20 already holds "20" on frames 0..3
    D = dict(drawn={(fi, 20): ("20", "piece_confirmed") for fi in range(4)})
    raw_reads = {10: [(5, "20", 0.80)]}

    # min_ocr_reads=2 should skip because only 1 read exists
    rep_strict = voa.apply(
        T, D, raw_reads, None, root, min_ocr_reads=2,
        vlm_caller=lambda c: {"number": "20", "confidence": "high", "prompt_tokens": 100, "completion_tokens": 10},
    )
    assert rep_strict["pieces_considered"] == 0
    assert rep_strict["pieces_named"] == 0

    # min_ocr_reads=1 names only frames 4..7 (not 0..3 where tid 20 holds "20")
    rep = voa.apply(
        T, D, raw_reads, None, root, min_ocr_reads=1,
        vlm_caller=lambda c: {"number": "20", "confidence": "high", "prompt_tokens": 100, "completion_tokens": 10},
    )
    assert rep["frames_named"] == 4
    assert (0, 10) not in D["drawn"]
    assert D["drawn"][(5, 10)] == ("20", "vlm_ocr_agree")


def test_kit_gate_rejects_shadowed_away_player():
    """Shadowed away player (low L*, neutral chroma) must be rejected by chroma guard."""
    model = {
        "shirt": {
            "mu": [158.0, 8.0, -7.5],
            "sd": [48.0, 5.5, 12.2],
            "centres": [[0.77, -0.72, 0.56], [-0.79, 0.74, -0.57]],
            "team": ["B", "A"],
        },
        "sock": {
            "mu": [152.0, 2.2, -8.2],
            "sd": [50.0, 5.7, 12.5],
            "centres": [[0.75, -0.58, 0.69], [-0.77, 0.59, -0.70]],
            "team": ["B", "A"],
        },
    }
    shadowed_away = np.array([[100, 1, 0, 0, 87.0, 6.0, 0.0, 0, 0, 0, 109.5, 5.0, 2.0]])
    real_home = np.array([[100, 2, 0, 0, 125.0, 12.0, -14.0, 0, 0, 0, 120.0, 5.0, -20.0]])
    rows = np.vstack([shadowed_away, real_home])
    kg = {"rows": rows, "by_tid": {1: [(100, 0)], 2: [(100, 1)]}, "model": model}
    assert voa._piece_passes_kit_gate(kg, 1, 90, 110) is False
    assert voa._piece_passes_kit_gate(kg, 2, 90, 110) is True
