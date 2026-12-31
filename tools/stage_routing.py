"""Score intermediate single-digit regression cases on their own pipeline stage."""
import json
import pickle
import re
from pathlib import Path


def score_routed(ev, cases, drawn, idx, drawn_path, root, game=None,
                 single_digit=None, single_digit_tracks=None, pitch=None):
    """Return results in case order, reading dup3sd_b_{game}.pkl from the same run."""
    active = [c for c in cases["cases"] if c.get("status") != "superseded"]
    for c in active:
        if c.get("stage", "final") not in ("final", "single_digit"):
            raise ValueError(f"unknown regression stage {c.get('stage')!r} for {c.get('id')}")
    staged = [c for c in active if c.get("stage", "final") == "single_digit"]
    if not staged:
        return ev.score_cases(cases, drawn, idx, pitch), None

    p = Path(drawn_path).absolute()
    if game is None:
        m = re.match(r"(?:dup3sd_b_(game_b|game_a)\.pkl|(game_b|game_a)_)", p.name)
        if m:
            game = m.group(1) or m.group(2)
        elif cases.get("game_id") == "game_a":
            game = "game_a"
        else:
            raise ValueError(f"cannot determine game for single-digit cases from {drawn_path}")
    expected = f"dup3sd_b_{game}.pkl"
    if single_digit:
        sp = Path(single_digit)
    elif p.name == expected:
        sp = p
    else:
        run = p.parent.parent if p.parent.name in ("umpire", "rules") else p.parent
        sp = run / expected
    tp = Path(single_digit_tracks) if single_digit_tracks else Path(root) / "v5" / "tracks_cleaned_v5.json"
    for f in (sp, tp):
        if not f.is_file():
            raise FileNotFoundError(f"single-digit regression input missing: {f}")
    with open(sp, "rb") as f:
        data = pickle.load(f)
    sd = data["drawn"] if isinstance(data, dict) and "drawn" in data else data
    with open(tp) as f:
        si = ev.index_tracks(json.load(f))
    final = dict(cases, cases=[c for c in active if c.get("stage", "final") == "final"])
    rows = ev.score_cases(final, drawn, idx, pitch)
    rows += [dict(r, stage="single_digit") for r in ev.score_cases(dict(cases, cases=staged), sd, si, pitch)]
    by_id = {r["id"]: r for r in rows}
    return [by_id[c["id"]] for c in active], dict(drawn=str(sp), tracks=str(tp))


def has_stages(cases):
    return any(c.get("stage", "final") != "final" and c.get("status") != "superseded" for c in cases["cases"])
