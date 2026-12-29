import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import split_tracks as st


def _old_scene(tracks):
    from collections import defaultdict
    steps = defaultdict(list)
    for mp in tracks.values():
        fs = sorted(mp)
        for a, b in zip(fs, fs[1:]):
            if b - a != 1:
                continue
            xa, ya = mp[a]
            xb, yb = mp[b]
            steps[b].append((xb - xa, yb - ya))
    return {b: np.median(np.array(v), axis=0) for b, v in steps.items() if len(v) >= 4}


def test_scene_motion_matches_numpy_median():
    rng = np.random.default_rng(0)
    tracks = {}
    for tid in range(12):
        mp = {}
        x, y = 10.0, 20.0
        for f in range(40):
            if rng.random() < 0.15:
                continue
            x += float(rng.normal())
            y += float(rng.normal())
            mp[f] = (x, y)
        tracks[tid] = mp
    got = st.estimate_scene_motion(tracks)
    exp = _old_scene(tracks)
    assert set(got) == set(exp)
    for k in exp:
        assert np.array_equal(got[k], exp[k])


def test_jump_cuts_scalar_distance_matches_norm():
    frames = list(range(0, 30))
    feet = {f: (float(f), float(f) * 0.5) for f in frames}
    feet[15] = (80.0, 40.0)
    heights = {f: 40.0 for f in frames}
    scene = {f: np.array([0.2, -0.1]) for f in frames}
    cuts = st.jump_cuts(frames, feet, heights, scene)
    assert isinstance(cuts, list)

def test_fast_kit_block_matches_lookup_gate(tmp_path):
    import json, os, pickle, types
    import kit_block_fast
    rng = np.random.default_rng(1)
    rows, piece_of, pieces = [], {}, []
    for tid in range(1, 7):
        fs = list(range(10))
        pieces.append(dict(tid=tid, frames=fs))
        for f in fs:
            piece_of[(tid, f)] = tid - 1
            colour = (rng.normal(0 if tid % 2 else 10, 1, 9)).tolist()
            if f == 3:
                colour[0] = float("nan")
            rows.append([f, tid, 0, 0] + colour)
    rows.append([99, 99, 0, 0] + [0.0] * 9)
    part = dict(mu=[0, 0, 0], sd=[1, 1, 1], centres=[[0, 0, 0], [10, 10, 10]], team=["A", "B"])
    bands, model, drawn = (str(tmp_path / n) for n in ("b.npz", "m.json", "d.pkl"))
    np.savez(bands, rows=np.array(rows, float))
    Path(model).write_text(json.dumps(dict(shirt=part, sock=part)))
    D = dict(drawn={}, piece_of=piece_of, pieces=pieces)
    Path(drawn).write_bytes(pickle.dumps(D))

    gate = Path(__file__).resolve().parents[1] / "src" / "lookup_gate.py"
    src = gate.read_text()
    src = src[:src.index("new = dict(drawn)")]
    stub = types.ModuleType("safe_output")
    stub.begin_run = lambda *a, **k: None
    saved, argv = sys.modules.get("safe_output"), sys.argv
    ns = {"__file__": str(gate)}
    try:
        sys.modules["safe_output"] = stub
        sys.argv = [str(gate), bands, model, drawn, "", ""]
        exec(compile(src, str(gate), "exec"), ns)
    finally:
        sys.argv = argv
        if saved is None:
            sys.modules.pop("safe_output", None)
        else:
            sys.modules["safe_output"] = saved
    expected = {(f, pieces[i]["tid"]) for i, dec in ns["piece_dec"].items() if not ns["confirmed"](*dec)
                for f in pieces[i]["frames"]}
    assert expected
    assert kit_block_fast.kit_blocked(D, bands, model, drawn) == expected


def test_build_v6_1k(tmp_path):
    import json, os, pickle, subprocess
    frames = [dict(win_frame=f, tracks=[dict(track_id=1, team="A", conf=0.9, bbox=[10 + f, 10, 40 + f, 90])])
              for f in range(60)]
    reads = {f"{f}:1": dict(reads=[["12", 0.99]]) for f in range(0, 60, 5)}
    inputs = dict(tracks=dict(frames=frames), reads=reads, kit={f"{f}:1": [0.1] for f in range(60)},
                  profiles=dict(tracks={"1": dict(player_name="player_12", jersey_number=12)}))
    cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "src" / "build_v6_1k.py"),
           "--root", str(tmp_path)]
    for k, v in inputs.items():
        (tmp_path / f"{k}.json").write_text(json.dumps(v))
        cmd += [f"--{k}", f"{k}.json"]
    env = {k: v for k, v in os.environ.items() if k != "FHT_RUN_DIR"}
    subprocess.run(cmd, check=True, env=env, capture_output=True)
    run = next(p for p in tmp_path.iterdir() if p.name.startswith("v6_1k_"))
    out = pickle.loads((run / "v6_1k_drawn.pkl").read_bytes())
    assert out["drawn"][(0, 1)] == ("12", "piece_confirmed")
