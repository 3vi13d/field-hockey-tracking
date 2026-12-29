import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import clean_kit_bands as ckb  # noqa: E402
import prepare_name_drop_kit as prep  # noqa: E402


def _frame():
    img = np.zeros((120, 160, 3), np.uint8)
    img[:] = (40, 40, 200)
    return img


def test_overlap_flags():
    flags = ckb.overlap_flags([[0, 0, 20, 40], [5, 0, 25, 40], [100, 0, 120, 40]])
    assert flags.tolist() == [True, True, False]
    assert ckb.overlap_flags([[0, 0, 1, 1]]).tolist() == [False]


def test_fully_covered_box_is_unknown():
    img = _frame()
    box = (20, 10, 60, 110)
    alone = np.array(ckb.clean_box_bands(img, box, []), float)
    assert np.isfinite(alone).all()
    covered = np.array(ckb.clean_box_bands(img, box, [box]), float)
    assert np.isnan(covered).all()
    assert ckb.removed_by_cleaning(alone, covered)
    assert not ckb.removed_by_cleaning(alone, alone)


def test_extract_and_clean_scripts(tmp_path):
    video = str(tmp_path / "clip.avi")
    w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    w.write(_frame())
    w.release()
    tracks = dict(frames=[dict(win_frame=0, tracks=[
        dict(track_id=1, team="A", conf=0.9, bbox=[10, 10, 50, 110]),
        dict(track_id=2, team="B", conf=0.9, bbox=[10, 10, 50, 110]),
        dict(track_id=3, team="A", conf=0.9, bbox=[100, 10, 140, 110], interpolated=True)])])
    tp = tmp_path / "t.json"
    tp.write_text(json.dumps(tracks))
    env = {k: v for k, v in os.environ.items() if k != "FHT_RUN_DIR"}
    r1, r2 = tmp_path / "a_20261229_000000", tmp_path / "b_20261229_000000"
    r1.mkdir(); r2.mkdir()
    subprocess.run([sys.executable, str(SRC / "extract_clean_bands.py"), str(tmp_path), video, str(tp), "out.npz",
                    "--run-dir", str(r1)], check=True, env=env, capture_output=True)
    z = np.load(r1 / "out.npz")
    assert np.isnan(z["rows"][:, 4:13]).all()
    assert z["overlap_removed"].tolist() == [True, True, False]
    assert sorted(map(tuple, z["overlap"].tolist())) == [(0, 1), (0, 2)]
    raw = z["rows"].copy()
    raw[:, 4:13] = 50.0
    np.savez(tmp_path / "raw.npz", rows=raw)
    subprocess.run([sys.executable, str(SRC / "clean_kit_bands.py"), str(tmp_path), video, str(tp),
                    str(tmp_path / "raw.npz"), "clean.npz", "--run-dir", str(r2)],
                   check=True, env=env, capture_output=True)
    c = np.load(r2 / "clean.npz")
    assert np.isnan(c["rows"][:, 4:13]).all()
    assert c["overlap_removed"].tolist() == [True, True, False]


def test_lookup_records_overlap():
    part = dict(mu=[0, 0, 0], sd=[1, 1, 1], centres=[[0, 0, 0], [10, 10, 10]], team=["A", "B"])
    D = dict(pieces=[dict(tid=1, start=0, end=2, frames=[0, 1, 2])], piece_of={(1, f): 0 for f in range(3)})
    rows = np.array([[f, 1, 0, 0] + [0.0] * 9 for f in range(3)], float)
    out = prep.build_team_lookup(D, rows, dict(shirt=part, sock=part), dict(kit_switch_frames=2),
                                 overlap=np.array([[2, 1], [0, 1]]))
    assert out["0"]["overlap"] == [0, 2]
