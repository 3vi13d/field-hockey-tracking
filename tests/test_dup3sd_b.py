import json
import os
import pickle
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
import dup3sd_b_config as dcfg  # noqa: E402

EXAMPLE = os.path.join(ROOT, "configs", "dup3sd_b.example.json")
PART = dict(mu=[0, 0, 0], sd=[1, 1, 1], centres=[[0, 0, 0], [10, 10, 10]], team=["A", "B"])


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if path.endswith(".pkl"):
        with open(path, "wb") as f:
            pickle.dump(obj, f)
    elif path.endswith(".npy"):
        np.save(path, obj)
    elif path.endswith(".npz"):
        np.savez(path, rows=obj)
    else:
        with open(path, "w") as f:
            json.dump(obj, f)
    return path


def _fixture(root, game="game_a", dup_tid=2):
    P = dcfg.input_paths(dcfg.load_config(EXAMPLE), str(root), game)
    frames, boxes, rows, drawn, piece_of = [], [], [], {}, {}
    for f in range(8):
        tracks = [dict(track_id=dup_tid, team="A", conf=0.8, bbox=[100, 100, 140, 200])]
        if f < 5:
            tracks.append(dict(track_id=1, team="A", conf=0.9, bbox=[100, 100, 140, 200]))
            drawn[(f, 1)] = ("12", "piece_confirmed")
        frames.append(dict(win_frame=f, tracks=tracks))
        for t in tracks:
            tid = t["track_id"]
            boxes.append([f, tid, 10.0, 10.0])
            rows.append([f, tid, 0, 0] + [0.0] * 9)
            piece_of[(tid, f)] = 0 if tid == 1 else 1
    _write(P["tracks"], dict(frames=frames))
    _write(P["boxes"], np.array(boxes, float))
    _write(P["reads"], {})
    _write(P["bands"], np.array(rows, float))
    _write(P["cluster_model"], dict(shirt=PART, sock=PART))
    _write(P["digit_geometry"], [])
    pieces = [dict(tid=1, start=0, end=4, frames=list(range(5))),
              dict(tid=dup_tid, start=0, end=7, frames=list(range(8)))]
    base = _write(P["base_drawn"], dict(drawn=drawn, piece_of=piece_of, pieces=pieces, split_log=[]))
    return base


def _run(script, *args):
    env = dict(os.environ, FHT_DUP3SD_B_CONFIG=EXAMPLE)
    env.pop("FHT_RUN_DIR", None)
    subprocess.run([sys.executable, os.path.join(SRC, script), *map(str, args)], check=True, env=env,
                   capture_output=True)


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def test_example_config_is_per_game():
    cfg = dcfg.load_config(EXAMPLE)
    assert dcfg.keeper_ids(cfg, "game_a") == {9001, 9002}
    assert dcfg.keeper_ids(cfg, "game_b") == set()
    assert dcfg.keeper_ids(cfg, "unknown") == set()
    assert dcfg.input_paths(cfg, "r", "game_b")["bands"].endswith("game_b_bands.npz")
    assert "7" in dcfg.single_digits(cfg)


def test_clear_keeper_carries_keeps_confirmed_names():
    drawn = {(0, 5): ("3", "dup_box"), (1, 5): ("3", "piece_confirmed"), (0, 6): ("4", "dup_box")}
    out, removed = dcfg.clear_keeper_carries(drawn, {5})
    assert out[(0, 5)] is None
    assert out[(1, 5)] == ("3", "piece_confirmed")
    assert out[(0, 6)] == ("4", "dup_box")
    assert removed == [(0, 5, "3", "dup_box")]


def test_duplicate_box_carry_and_apply(tmp_path):
    base = _fixture(tmp_path)
    dup, out = tmp_path / "dup.pkl", tmp_path / "out.pkl"
    _run("dup3sd_b.py", tmp_path, "game_a", dup, base)
    d = _load(dup)
    assert d["drawn"][(6, 2)] == ("12", "dup_box")
    assert (0, 2) in d["suppressed"]
    _run("apply_dup3sd_b.py", tmp_path, "game_a", dup, out, base)
    o = _load(out)
    assert o["drawn"][(6, 2)] == ("12", "dup_box")
    assert o["duplicate_frames_left"] == 0


def test_configured_keeper_loses_carried_name(tmp_path):
    base = _fixture(tmp_path, dup_tid=9001)
    dup, out = tmp_path / "dup.pkl", tmp_path / "out.pkl"
    _run("dup3sd_b.py", tmp_path, "game_a", dup, base)
    _run("apply_dup3sd_b.py", tmp_path, "game_a", dup, out, base)
    o = _load(out)
    assert o["drawn"][(6, 9001)] is None
    assert o["gk_removed"]


def test_folded_runner(tmp_path):
    base = _fixture(tmp_path)
    runner = tmp_path / "fake_runner.py"
    runner.write_text(
        "import pickle, sys, safe_output as wg\n"
        "wg.begin_run(sys.argv[1], 'v6_19c')\n"
        "D = pickle.load(open(sys.argv[4], 'rb'))\n"
        "wg.dump_pickle(D, wg.out_path(sys.argv[2] + '_v6_19c_drawn.pkl'))\n")
    run = tmp_path / "fold_20261229_000000"
    run.mkdir()
    env = dict(os.environ, FHT_DUP3SD_B_CONFIG=EXAMPLE, FHT_V6_19C_RUNNER=str(runner))
    env.pop("FHT_RUN_DIR", None)
    subprocess.run([sys.executable, os.path.join(SRC, "run_dup3sd_b_folded.py"), str(tmp_path), "game_a",
                    "unused", base, "--run-dir", str(run)], check=True, env=env, capture_output=True)
    o = _load(run / "dup3sd_b_game_a.pkl")
    assert o["drawn"][(6, 2)] == ("12", "dup_box")
    assert o["gk_carry_cleared"] == []
    assert not (run / "dup3_game_a.pkl").exists()


def test_gk_clear_script(tmp_path):
    inp = _write(str(tmp_path / "in.pkl"), dict(drawn={(0, 9001): ("3", "carry_forward")}))
    _run("gk_clear_dup3sd_b.py", tmp_path, "game_a", inp)
    runs = [p for p in tmp_path.iterdir() if p.name.startswith("dup3sd_b_")]
    assert _load(runs[0] / "dup3sd_b_game_a.pkl")["drawn"][(0, 9001)] is None
