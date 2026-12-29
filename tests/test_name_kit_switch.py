import ast, math, statistics
from pathlib import Path

def load():
    path = Path(__file__).resolve().parents[1] / "src" / "clean_single_digit_name_kit.py"
    tree = ast.parse(path.read_text())
    names = {"kit_split_frames", "appearance_changed"}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    env = {"math": math, "statistics": statistics}
    exec(compile(tree, str(path), "exec"), env)
    return env["kit_split_frames"]

def test_sustained_sock_switch_without_gap():
    split = load()
    piece = dict(start=0, end=8, frames=list(range(9)))
    kit = [[f, "A", "A" if f < 3 else "B"] for f in range(9)]
    reads = [dict(frame=1, digit="2")]
    blocked, parts = split(piece, "2", reads, kit, 3, "A")
    assert blocked == set(range(3, 9))
    assert [s for s, _ in parts] == ["team_a", "opposition"]
    assert split(piece, "2", reads, kit, 7, "A") == (set(), [])

def test_brief_change_and_return_to_team_a():
    split = load()
    piece = dict(start=0, end=8, frames=list(range(9)))
    kit = [[f, "A", "A"] for f in range(9)]
    kit[1][1] = "B"
    assert split(piece, "2", [], kit, 2, "A") == (set(), [])
    for f in (3, 4):
        kit[f][1] = "B"
    blocked, _ = split(piece, "2", [dict(frame=7, digit="2")], kit, 2, "A")
    assert blocked == {3, 4}

def test_part_with_conflicting_digit():
    split = load()
    piece = dict(start=0, end=5, frames=list(range(6)))
    kit = [[0, "A", "A"], [1, "A", "B"], [2, "A", "B"],
           [3, "A", "A"], [4, "A", "A"], [5, "A", "A"]]
    blocked, _ = split(piece, "2", [dict(frame=4, digit="5")], kit, 2, "A")
    assert blocked == {1, 2, 3, 4, 5}

MODEL = {name: dict(sd=[10, 10, 10], centres=[[0, 0, 0], [4, 4, 4]], team=["A", "B"])
         for name in ("shirt", "sock")}

def test_switch_includes_preceding_unsampled_frames():
    split = load()
    piece = dict(start=0, end=6, frames=list(range(7)))
    team_a = [0] * 9
    other = [40] * 9
    kit = [[0, "A", "A", team_a], [1, "A", "A", team_a], [2, None, None, team_a]]
    kit += [[f, "A", "B", other] for f in range(4, 7)]
    blocked, _ = split(piece, "2", [], kit, 3, "A", MODEL)
    assert blocked == {2, 3, 4, 5, 6}

def test_local_sock_change_without_body_appearance_change():
    split = load()
    piece = dict(start=0, end=5, frames=list(range(6)))
    team_a = [0] * 9
    background = [0, 0, 0, 0, 0, 0, 12, 0, 0]
    kit = [[f, "A", "A", team_a] for f in range(3)]
    kit += [[f, "A", "B", background] for f in range(3, 6)]
    assert split(piece, "8", [], kit, 3, "A", MODEL) == (set(), [])
