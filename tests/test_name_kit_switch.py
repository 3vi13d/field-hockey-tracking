import ast
from pathlib import Path

def load():
    path = Path(__file__).resolve().parents[1] / "src" / "clean_single_digit_name_kit.py"
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "kit_split_frames"]
    env = {}
    exec(compile(tree, str(path), "exec"), env)
    return env["kit_split_frames"]

def test_sustained_sock_switch_without_gap():
    split = load()
    piece = dict(start=0, end=8, frames=list(range(9)))
    kit = [[f, "A", "A" if f < 3 else "B"] for f in range(9)]
    reads = [dict(frame=1, digit="2")]
    blocked, parts = split(piece, "2", reads, kit, 3, "A")
    assert blocked == set(range(3, 9))
    assert [s for s, _ in parts] == ["Tam", "opposition"]
    assert split(piece, "2", reads, kit, 7, "A") == (set(), [])

def test_brief_change_and_return_to_tam():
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
