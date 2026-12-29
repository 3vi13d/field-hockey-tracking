import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import clean_single_digit_name_kit as ck  # noqa: E402
import prepare_name_drop_kit as prep  # noqa: E402
import run_name_drop_kit as runner  # noqa: E402
import safe_output as wg  # noqa: E402

PART = dict(mu=[0, 0, 0], sd=[1, 1, 1], centres=[[0, 0, 0], [10, 10, 10]], team=["A", "B"])
MODEL = dict(shirt=PART, sock=PART)


def _data():
    fs = list(range(6))
    D = dict(drawn={}, pieces=[dict(tid=1, start=0, end=5, frames=fs)], names={0: None},
             piece_of={(1, f): 0 for f in fs})
    rows = np.array([[f, 1, 0, 0] + [0.0] * 9 for f in fs], float)
    return D, rows


def test_build_team_lookup():
    D, rows = _data()
    out = prep.build_team_lookup(D, rows, MODEL, dict(kit_switch_frames=3))
    assert out["0"]["shirt"] == "A" and out["0"]["sock"] == "A"
    assert [o[0] for o in out["0"]["frame_kit"]] == list(range(6))
    assert prep.build_team_lookup(D, rows, MODEL, dict(kit_switch_frames=3), relevant={7}) == {}
    with pytest.raises(ValueError):
        prep.build_team_lookup(D, rows, MODEL, {})


def test_clean_accepts_current_and_legacy_cache_keys():
    sig = dict(team_frac=1.0, conf_med=0.9, kit_med=0.2, shirt_team="A", sock_team="A", n_other=0, internal_cuts=[])
    assert ck.clean(sig) == (True, [])
    legacy = dict(sig)
    legacy["t" + "am_frac"] = legacy.pop("team_frac")
    legacy["bl" + "ue_med"] = legacy.pop("kit_med")
    assert ck.clean(legacy) == (True, [])
    assert not ck.clean(dict(sig, sock_team="B"))[0]


def test_unsupported_frames():
    piece = dict(frames=[0, 1, 2, 20, 21])
    assert ck.unsupported_frames(piece, "3", [dict(frame=1, digit="3")]) == {20, 21}


def test_kit_split_is_preserved_by_later_stages(tmp_path):
    run = tmp_path / "kit_20261229_000000"
    run.mkdir()
    saved = wg._run_dir
    wg.set_run_dir(str(run))
    try:
        with runner.preserve_kit_splits(wg):
            wg.dump_pickle(dict(drawn={}, kit_split_blocked=[(4, 1, "3")]), wg.out_path("v6_8_drawn.pkl"))
            later = dict(drawn={(4, 1): ("3", "carry_forward"), (5, 1): ("3", "carry_forward")})
            wg.dump_pickle(later, wg.out_path("later.pkl"))
        out = pickle.loads((run / "later.pkl").read_bytes())
        assert out["drawn"][(4, 1)] is None
        assert out["drawn"][(5, 1)] == ("3", "carry_forward")
    finally:
        wg._run_dir = saved
        os.environ.pop("FHT_RUN_DIR", None)


def test_prepare_name_drop_kit(tmp_path):
    D, rows = _data()
    for d in ("v6_1k/work", "v6_8/work", "v6_6/work", "v6_9"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "v6_1k/work/v6_1k_drawn.pkl").write_bytes(pickle.dumps(D))
    sig = dict(digit="3", team_frac=1.0, conf_med=0.9, kit_med=0.2, frac_white=0.0, n_other=0, internal_cuts=[],
               frames=[[f, True, False] for f in range(6)])
    (tmp_path / "v6_8/work/signal_cache.pkl").write_bytes(pickle.dumps({"0": sig}))
    (tmp_path / "v6_6/work/digit_geometry.json").write_text(json.dumps([dict(piece=0, frame=1, digit="3")]))
    (tmp_path / "v6_9/build_piece_cache.py").write_text("pass\n")
    np.savez(tmp_path / "b.npz", rows=rows)
    (tmp_path / "m.json").write_text(json.dumps(MODEL))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(dict(bands="b.npz", cluster_model="m.json", kit_switch_frames=3)))
    env = {k: v for k, v in os.environ.items() if k != "FHT_RUN_DIR"}
    subprocess.run([sys.executable, str(SRC / "prepare_name_drop_kit.py"), str(tmp_path), str(cfg)],
                   check=True, env=env, capture_output=True)
    run = next(p for p in tmp_path.iterdir() if p.name.startswith("name_drop_kit_prep_"))
    out = pickle.loads((run / "v6_8_drawn.pkl").read_bytes())
    assert out["drawn"][(0, 1)] == ("3", "single_digit_clean")
