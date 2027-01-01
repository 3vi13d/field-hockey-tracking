"""Keep goalkeeper-only roster players off outfield and non-Tam tracks.

Ed's roster rule: a player the roster marks as goalkeeper-only (for example a keeper
listed under "goalkeepers") must never be a naming candidate for an outfield track or a
track on the other team. Some naming paths (single-digit cleaning, weighted single
digits, name conservation and backfill) can still put that number on such a track.

This is the last naming step of the rules/umpire stage. It runs after every stage that
can assign or restore a name, and removes a goalkeeper-only number from any box that is
not a goalkeeper box of that player's own side, both in the drawn names and in the name
fields of the tracks JSON that the canonical renderer reads. Goalkeeper-only status is
read from the roster file, never from a hardcoded number or player.
"""
import os

import named_low_confidence as nlc

# Team labels that mark a goalkeeper of each roster side (same sets as named_low_confidence).
OWN_GK = {
    "A": {"gk", "A_gk", "gk_A", "A_goalkeeper"},
    "B": {"B_gk", "gk_B", "B_goalkeeper"},
}


def goalkeeper_only_numbers(root):
    """Numbers the roster marks as goalkeepers, with the roster side of each."""
    path = os.path.join(root, "_pipeline", "varsity_home_roster.json")
    if not os.path.isfile(path):
        return {}
    rules = nlc.load_roster_rules(root)
    out = {}
    for num in rules["goalkeepers"]:
        p = rules["players"].get(num) or {}
        side = p.get("team", "A")
        side = {"home": "A", "away": "B"}.get(side, side)
        out[num] = side if side in OWN_GK else "A"
    return out


def _label(v):
    return nlc._label_of(v)


def _shown(t):
    rp = t.get("roster_profile") or {}
    names = set()
    if t.get("roster_confirmed") and rp.get("jersey_number") is not None:
        names.add(str(rp["jersey_number"]).strip())
    if t.get("roster_confirmed") and t.get("confirmed_jersey") is not None:
        names.add(str(t["confirmed_jersey"]).strip())
    return names


def _allowed(team, side):
    return team in OWN_GK[side]


def enforce(T, D, gk_numbers):
    """Remove goalkeeper-only names from boxes that are not that side's goalkeeper.

    gk_numbers maps jersey number -> roster side ("A" or "B"). Returns a report."""
    drawn = D["drawn"] if isinstance(D, dict) and "drawn" in D else D
    rep = dict(gk_only=sorted(gk_numbers), drawn_removed=0, track_names_removed=0,
               by_number={}, by_source={}, removed=[])
    if not gk_numbers:
        return rep
    boxes = {}
    for fr in T["frames"]:
        fi = fr["win_frame"]
        for t in fr["tracks"]:
            boxes[(fi, int(t["track_id"]))] = t

    def note(num, source):
        rep["by_number"][num] = rep["by_number"].get(num, 0) + 1
        rep["by_source"][source] = rep["by_source"].get(source, 0) + 1

    for key in list(drawn.keys()):
        v = drawn[key]
        num = _label(v)
        if num is None or num not in gk_numbers:
            continue
        fi, tid = int(key[0]), int(key[1])
        t = boxes.get((fi, tid))
        team = t.get("team") if t is not None else None
        if _allowed(team, gk_numbers[num]):
            continue
        drawn[key] = None
        rep["drawn_removed"] += 1
        source = v[1] if isinstance(v, (tuple, list)) and len(v) > 1 else None
        note(num, str(source))
        if len(rep["removed"]) < 200:
            rep["removed"].append(dict(frame=fi, track=tid, name=num, team=team, source=source, where="drawn"))

    for (fi, tid), t in boxes.items():
        shown = _shown(t)
        bad = [n for n in shown if n in gk_numbers and not _allowed(t.get("team"), gk_numbers[n])]
        if not bad:
            continue
        t["roster_confirmed"] = False
        t["confirmed_jersey"] = None
        t["roster_profile"] = None
        t["gk_only_name_removed"] = sorted(bad)
        rep["track_names_removed"] += 1
        if drawn.get((fi, tid)) is not None and _label(drawn.get((fi, tid))) not in bad:
            # The drawn name differs from the shown track name; leave drawn alone but record it.
            rep.setdefault("track_only", []).append([fi, tid, sorted(bad)])
    return rep
