import ast
from pathlib import Path


def load():
    path = Path(__file__).resolve().parents[1] / "src" / "clean_single_digit_name_kit.py"
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "crossing_split_frames"]
    env = {"SUBPIECE_GAP": 4}
    exec(compile(tree, str(path), "exec"), env)
    return env["crossing_split_frames"]


FRAMES = list(range(0, 10)) + list(range(16, 26))
PIECE = dict(start=0, end=25, frames=FRAMES)
READS = [dict(frame=2, digit="7"), dict(frame=20, digit="5"), dict(frame=21, digit="5")]


def test_dropout_inside_sustained_overlap_splits_support():
    split = load()
    assert split(PIECE, "5", READS, [7, 8, 9, 16], 3) == set(range(10))


def test_no_split_without_dropout_or_sustained_overlap():
    split = load()
    assert split(PIECE, "5", READS, None, 3) == set()
    assert split(PIECE, "5", READS, [8, 9], 3) == set()
    assert split(PIECE, "5", READS, [0, 1, 2], 3) == set()
    whole = dict(start=0, end=25, frames=list(range(26)))
    assert split(whole, "5", READS, [7, 8, 9], 3) == set()


def test_side_without_reads_keeps_digit():
    split = load()
    assert split(PIECE, "5", READS[1:], [7, 8, 9], 3) == set()
