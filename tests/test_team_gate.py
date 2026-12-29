import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import team_gate


def _rows():
    rows = []
    # team A: dark shirt, dark socks. team B: light shirt, light socks.
    for tid, shirt, sock in (
        (1, (40, 2, -8), (35, 1, -6)),
        (2, (42, 1, -7), (36, 2, -5)),
        (3, (38, 3, -9), (34, 0, -7)),
        (4, (180, 1, 2), (175, 8, 6)),
        (5, (185, 0, 1), (178, 9, 5)),
        (6, (178, 2, 3), (172, 7, 7)),
    ):
        for fi in range(6):
            mid = shirt
            rows.append([fi, tid, 0, 0, *shirt, *mid, *sock])
    return np.array(rows, float)


def test_offline_fit_maps_darker_shirt_to_a():
    model = team_gate.fit_team_clusters(_rows())
    assert sorted(model["shirt"]["team"]) == ["A", "B"]
    assert sorted(model["sock"]["team"]) == ["A", "B"]
    src = Path(team_gate.__file__).read_text()
    assert "import sklearn" not in src and "from sklearn" not in src


def test_lookup_drops_name_when_piece_is_not_confirmed():
    rows = _rows()
    model = team_gate.fit_team_clusters(rows)
    drawn = {(0, 1): ("7", "piece"), (0, 4): ("9", "piece")}
    piece_of = {(1, fi): 10 for fi in range(6)}
    piece_of.update({(4, fi): 20 for fi in range(6)})
    out = team_gate.apply_lookup_gate(rows, drawn, piece_of, model)
    assert out[(0, 1)] == ("7", "piece")
    assert out[(0, 4)] is None


def test_confirmed_rule():
    assert team_gate.confirmed("A", "A")
    assert not team_gate.confirmed("A", "B")
    assert not team_gate.confirmed("B", "A")
    assert team_gate.confirmed(None, "A")
    assert not team_gate.confirmed(None, "B")
    assert team_gate.confirmed(None, None)
