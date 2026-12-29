"""Tests for the output write guard (safe_output)."""
import csv
import os
import pickle
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safe_output as so  # noqa: E402


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    for key in ("FHT_RUN_DIR", "FHT_OVERWRITE"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    monkeypatch.setattr(so, "_run_dir", None)
    monkeypatch.setattr(so, "_overwrite", False)


def backups(folder, name):
    return sorted(f for f in os.listdir(folder) if f.startswith(name + ".bak_"))


def test_new_run_dir_naming_and_uniqueness(tmp_path):
    import datetime
    when = datetime.datetime(2026, 12, 28, 16, 30, 5)
    d = so.new_run_dir(tmp_path, "score", when)
    assert os.path.basename(d) == "score_20261228_163005" and os.path.isdir(d)
    with pytest.raises(so.OutputGuardError):
        so.new_run_dir(tmp_path, "score", when)
    d2 = so.new_run_dir(tmp_path, "speed")
    assert re.match(r"^speed_\d{8}_\d{6}$", os.path.basename(d2))
    with pytest.raises(so.OutputGuardError):
        so.new_run_dir(tmp_path, "../escape")


def test_begin_run_creates_then_joins_via_env_and_flags(tmp_path):
    argv = ["prog"]
    d = so.begin_run(tmp_path, "stage", argv)
    assert os.environ["FHT_RUN_DIR"] == os.path.realpath(d)
    argv2 = ["prog", "--run-dir", d, "x"]
    assert so.begin_run(tmp_path, "other", argv2) == os.path.realpath(d)
    assert argv2 == ["prog", "x"]
    argv3 = ["prog", "--overwrite", "a"]
    so.begin_run(tmp_path, "stage", argv3)
    assert argv3 == ["prog", "a"] and os.environ["FHT_OVERWRITE"] == "1"


def test_write_fails_on_existing_file(tmp_path):
    d = so.begin_run(tmp_path, "stage", [])
    p = so.out_path("out.pkl")
    so.dump_pickle({"a": 1}, p)
    with pytest.raises(so.OutputGuardError):
        so.dump_pickle({"a": 2}, p)
    with pytest.raises(so.OutputGuardError):
        so.dump_json({}, so.out_path("out.pkl"))
    assert pickle.load(open(p, "rb")) == {"a": 1}
    assert backups(d, "out.pkl") == []


def test_overwrite_backs_up_then_writes(tmp_path):
    d = so.begin_run(tmp_path, "stage", ["prog", "--overwrite"])
    p = so.out_path("out.json")
    so.dump_json({"v": 1}, p)
    so.dump_json({"v": 2}, p)
    b = backups(d, "out.json")
    assert len(b) == 1 and re.match(r"^out\.json\.bak_\d{8}_\d{6}(_\d+)?$", b[0])
    import json
    assert json.load(open(os.path.join(d, b[0]))) == {"v": 1}
    assert json.load(open(p)) == {"v": 2}
    so.dump_json({"v": 3}, p)
    assert len(backups(d, "out.json")) == 2


def test_write_outside_run_dir_refused(tmp_path):
    old = tmp_path / "v6_old" / "work"
    old.mkdir(parents=True)
    so.begin_run(tmp_path, "stage", ["prog", "--overwrite"])
    target = old / "drawn.pkl"
    target.write_bytes(b"original")
    for path in (target, os.path.join(so.run_dir(), "..", "v6_old", "work", "new.pkl")):
        with pytest.raises(so.OutputGuardError):
            so.dump_pickle({}, str(path))
    assert target.read_bytes() == b"original"
    assert not (old / "new.pkl").exists()
    with pytest.raises(so.OutputGuardError):
        so.set_run_dir(str(tmp_path / "v6_old"))


def test_in_path_prefers_same_run_output(tmp_path):
    legacy = tmp_path / "v6_old_drawn.pkl"
    legacy.write_bytes(b"legacy")
    so.begin_run(tmp_path, "stage", [])
    assert so.in_path(str(legacy)) == str(legacy)
    so.dump_pickle(1, so.out_path(str(legacy)))
    assert so.in_path(str(legacy)) == so.out_path(str(legacy))


def test_numpy_helpers_guarded(tmp_path):
    np = pytest.importorskip("numpy")
    so.begin_run(tmp_path, "stage", [])
    so.save_npy(so.out_path("a"), np.arange(3))
    so.save_npz(so.out_path("b.npz"), rows=np.arange(3))
    with pytest.raises(so.OutputGuardError):
        so.save_npy(so.out_path("a.npy"), np.arange(3))
    with pytest.raises(so.OutputGuardError):
        so.save_npz(so.out_path("b.npz"), rows=np.arange(3))


def write_csv(p, rows):
    with open(p, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def test_scorecard_append_only_with_backup(tmp_path):
    p = tmp_path / "scorecards.csv"
    write_csv(p, [["run", "date", "metric"], ["v1", "2026-12-27", "precision"]])
    old = p.read_bytes()
    bak = so.append_scorecard_rows(p, [["v2", "2026-12-28", "precision"], {"run": "v2", "metric": "coverage"}])
    assert bak and re.search(r"\.bak_\d{8}_\d{6}", bak)
    assert open(bak, "rb").read() == old
    new = p.read_bytes()
    assert new.startswith(old)
    assert new[len(old):] == b"v2,2026-12-28,precision\nv2,,coverage\n"
    bak2 = so.append_scorecard_rows(p, [["v3", "2026-12-28", "recall"]])
    assert bak2 != bak and open(bak2, "rb").read() == new


def test_scorecard_append_without_trailing_newline(tmp_path):
    p = tmp_path / "scorecards.csv"
    p.write_bytes(b"run,date\nv1,2026-12-27")
    so.append_scorecard_rows(p, [["v2", "2026-12-28"]])
    assert p.read_bytes() == b"run,date\nv1,2026-12-27\nv2,2026-12-28\n"


def test_scorecard_detects_modification_and_restores(tmp_path, monkeypatch):
    p = tmp_path / "scorecards.csv"
    write_csv(p, [["run", "date"], ["v1", "2026-12-27"]])
    old = p.read_bytes()
    real_open = open

    def clobbering_open(path, mode="r", *a, **kw):
        if os.fspath(path) == str(p) and mode == "ab":
            real_open(path, "wb").write(b"run,date\nrewritten\n")
        return real_open(path, mode, *a, **kw)

    monkeypatch.setattr(so, "open", clobbering_open, raising=False)
    with pytest.raises(so.OutputGuardError):
        so.append_scorecard_rows(p, [["v2", "2026-12-28"]])
    assert p.read_bytes() == old


def test_subfolder_of_run_dir_allowed_but_version_folder_not(tmp_path):
    d = so.new_run_dir(tmp_path, "speed")
    sub = os.path.join(d, "rep_00")
    os.mkdir(sub)
    assert so.set_run_dir(sub) == os.path.realpath(sub)
    so.dump_json({}, so.out_path("t.json"))
    assert os.path.exists(os.path.join(sub, "t.json"))
    v = tmp_path / "v6_9"
    v.mkdir()
    with pytest.raises(so.OutputGuardError):
        so.set_run_dir(str(v))


def test_cli_without_run_dir_still_refuses_existing_output(tmp_path):
    p = tmp_path / "out.json"
    so.dump_json({"v": 1}, str(p))
    with pytest.raises(so.OutputGuardError):
        so.dump_json({"v": 2}, str(p))
    so.dump_json({"v": 2}, str(p), overwrite=True)
    assert len(backups(tmp_path, "out.json")) == 1


def test_refused_output_check_creates_no_run_folder(tmp_path):
    old = tmp_path / "v_old"
    old.mkdir()
    target = old / "result.mp4"
    target.write_bytes(b"original")
    for flags in ([], ["--overwrite"]):
        with pytest.raises(so.OutputGuardError):
            so.begin_run(tmp_path, "render", ["prog"] + flags, outputs=[target], direct=True)
        assert os.listdir(tmp_path) == ["v_old"]
        assert "FHT_RUN_DIR" not in os.environ
    assert target.read_bytes() == b"original"


@pytest.mark.parametrize("script", ["render_overlay.py", "pre_delivery_qa_gate.py", "match_stats.py", "stitch_tracks.py", "track_players.py"])
def test_stage_cli_refuses_existing_output(script, tmp_path, monkeypatch):
    import subprocess
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    monkeypatch.syspath_prepend(src)
    # Build the required arguments from the script's own argparse definitions.
    import ast
    path = os.path.join(src, script)
    tree = ast.parse(open(path).read())
    args = []
    target = tmp_path / "existing_output"
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument":
            required = any(k.arg == "required" and isinstance(k.value, ast.Constant) and k.value.value is True for k in n.keywords)
            if required and n.args and isinstance(n.args[0], ast.Constant) and str(n.args[0].value).startswith("--"):
                flag = n.args[0].value
                args.extend([flag, str(target) if flag == "--out" else str(tmp_path / "missing")])
    if "--out" not in args:
        args.extend(["--out", str(target)])
    if script == "track_players.py":
        pytest.importorskip("ultralytics")
    target.write_bytes(b"original")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("FHT_RUN_DIR", None)
    env.pop("FHT_OVERWRITE", None)
    result = subprocess.run([sys.executable, "-B", path] + args, cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode != 0
    assert "refusing to overwrite existing output" in result.stderr, result.stderr
    assert target.read_bytes() == b"original"
    assert os.listdir(tmp_path) == ["existing_output"]
