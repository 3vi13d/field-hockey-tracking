"""Draw already-named boxes whose confidence is below the renderer cutoff.

The canonical renderer skips every box under 0.30 confidence. A named player can drop
under that cutoff for a few frames and disappear even though the name is known.
Restore those boxes only when the same name is not already drawn in the frame, and
restore at most one box per name. Suppressed duplicates (confidence 0) stay hidden.
"""

import json
import os

MIN_CONF = 0.30
DRAW_CONF = 0.30


def _label_of(v):
    if v is None:
        return None
    if isinstance(v, (tuple, list)):
        return None if not v or v[0] is None else str(v[0])
    return str(v)


def _name(fi, t, drawn):
    name = _label_of(drawn.get((fi, t["track_id"])))
    if name is not None:
        return name
    if t.get("roster_confirmed") and t.get("confirmed_jersey") is not None:
        return str(t["confirmed_jersey"])
    return None


GK_ROLES = {"gk", "gk_only", "goalkeeper", "goalkeeper_only"}


def _jersey(v):
    return str(v).strip()


def load_roster_rules(root):
    """Read naming restrictions from the game's roster."""
    path = os.path.join(root, "_pipeline", "varsity_home_roster.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8") as f:
        roster = json.load(f)
    players = {}
    raw = roster.get("players", {})
    entries = raw.items() if isinstance(raw, dict) else (
        (p.get("jersey", p.get("number")), p) for p in raw if isinstance(p, dict))
    for num, p in entries:
        if num is not None:
            players[_jersey(num)] = p if isinstance(p, dict) else dict(name=str(p))
    keepers = set()
    for num, p in players.items():
        role = str(p.get("role", "")).strip().lower().replace("-", "_").replace(" ", "_")
        if role in GK_ROLES or p.get("gk_only") is True or p.get("goalkeeper_only") is True:
            keepers.add(num)
    for g in roster.get("goalkeepers", []) or []:
        if isinstance(g, dict) and g.get("jersey") is not None and _jersey(g["jersey"]):
            num = _jersey(g["jersey"])
            keepers.add(num)
            players.setdefault(num, g)
    inactive = set()
    for p in roster.get("inactive", []) or []:
        num = p.get("jersey") if isinstance(p, dict) else p
        if num is None:
            continue
        num = _jersey(num)
        active = players.get(num)
        if active is None:
            inactive.add(num)
        elif isinstance(p, dict):
            def full(x):
                return str(x.get("name") or (str(x.get("first_name", "")) + " " + str(x.get("last_name", "")))).strip().lower()
            if full(p) and full(p) == full(active):
                inactive.add(num)
    for num, p in players.items():
        if p.get("active") is False:
            inactive.add(num)
    return dict(players=players, goalkeepers=keepers, inactive=inactive)


def roster_violation(t, name, rules):
    if rules is None:
        return None
    prof = t.get("roster_profile") or {}
    team = t.get("team", "B")
    names = {_jersey(name)}
    if t.get("roster_confirmed") and prof.get("jersey_number") is not None:
        names.add(_jersey(prof["jersey_number"]))
    if t.get("roster_confirmed") and t.get("confirmed_jersey") is not None:
        names.add(_jersey(t["confirmed_jersey"]))
    if len(names) != 1:
        return "conflicting names on box"
    num = next(iter(names))
    p = rules["players"].get(num)
    if p is None:
        return "name not on roster"
    if num in rules["inactive"]:
        return "inactive roster player"
    side = p.get("team", "A")
    side = {"home": "A", "away": "B"}.get(side, side)
    if side not in ("A", "B"):
        return "unknown roster team"
    own_gk = {"A": {"gk", "A_gk", "gk_A", "A_goalkeeper"},
              "B": {"B_gk", "gk_B", "B_goalkeeper"}}[side]
    if num in rules["goalkeepers"]:
        return None if team in own_gk else "goalkeeper-only player on non-goalkeeper track"
    if team != side and team not in own_gk:
        return "roster player on different team or official track"
    return None


def keep_named(T, D, roster_rules=None):
    drawn = D["drawn"] if isinstance(D, dict) and "drawn" in D else D
    restored = 0
    frames = []
    blocked = []
    for fr in T["frames"]:
        fi = fr["win_frame"]
        visible = set()
        candidates = {}
        for t in fr["tracks"]:
            if t.get("staff"):
                continue
            name = _name(fi, t, drawn)
            if name is None:
                continue
            conf = float(t.get("conf", 1.0))
            if conf >= MIN_CONF:
                visible.add(name)
            elif conf > 0.0 and not t.get("dup_box_suppressed_by"):
                candidates.setdefault(name, []).append(t)
        changed = []
        for name, boxes in candidates.items():
            if name in visible:
                continue
            eligible = []
            for t in boxes:
                reason = roster_violation(t, name, roster_rules)
                if reason:
                    blocked.append(dict(frame=fi, track=t["track_id"], name=name, reason=reason))
                else:
                    eligible.append(t)
            if not eligible:
                continue
            boxes = eligible
            best = max(boxes, key=lambda t: (float(t.get("conf", 0.0)), -int(t["track_id"])))
            best["low_conf_named_from_conf"] = best.get("conf", 0.0)
            best["conf"] = DRAW_CONF
            changed.append(best["track_id"])
            restored += 1
        if changed:
            frames.append(dict(frame=fi, tracks=changed))
    return dict(restored_frames=restored, frames=frames, blocked=blocked)
