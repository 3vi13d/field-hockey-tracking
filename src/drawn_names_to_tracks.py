"""Copy the final drawn names onto the tracks the canonical renderer reads.

Name conservation (and any later naming stage) records its names in the drawn pickle, keyed by
(frame, track_id). The canonical renderer draws names only from the tracks JSON (roster_profile with
roster_confirmed), so a name that exists only in the drawn pickle never reaches the film. This step
puts every final drawn team A name on its box in the tracks, so the film shows the same names the
scorer and the regression cases check. Existing names are never changed.
"""
import json
import os


def label_of(v):
    if v is None:
        return None
    if isinstance(v, (tuple, list)):
        return None if not v or v[0] is None else str(v[0])
    return str(v)


def roster_names(root):
    """jersey number -> (player name, team) for the home roster side (team A).

    The roster of record is _pipeline/varsity_home_roster.json, the same file the naming stages use.
    player_profiles.json holds per-track identities and leaves out players never confirmed on a track,
    so it only fills numbers the roster file does not list, followed by the approved override."""
    out = {}
    roster_path = os.path.join(root, "_pipeline", "varsity_home_roster.json")
    if os.path.exists(roster_path):
        with open(roster_path) as f:
            for num, v in json.load(f).get("players", {}).items():
                if isinstance(v, dict) and v.get("first_name"):
                    name = (v["first_name"] + " " + (v.get("last_name") or "")).strip()
                    out.setdefault(str(num), (name, "A"))
    path = os.path.join(root, "_pipeline", "player_profiles.json")
    if os.path.exists(path):
        with open(path) as f:
            raw = json.load(f)
        profiles = raw.get("tracks", raw) if isinstance(raw, dict) else {}
        for v in profiles.values():
            if isinstance(v, dict) and v.get("player_name") and v.get("jersey_number") is not None:
                out.setdefault(str(v["jersey_number"]), (v["player_name"], v.get("team")))
    extra = os.path.join(root, "_pipeline", "player_profiles_roster_override.json")
    if os.path.exists(extra):
        with open(extra) as f:
            for num, v in json.load(f).get("add", {}).items():
                if isinstance(v, dict) and v.get("player_name"):
                    out.setdefault(str(num), (v["player_name"], v.get("team")))
    return out


def _shown_number(t):
    rp = t.get("roster_profile") or {}
    if t.get("roster_confirmed") and rp.get("jersey_number") is not None:
        return str(rp["jersey_number"])
    return None


def apply(T, D, roster):
    """Put drawn names missing from the tracks onto their boxes. Returns a report."""
    drawn = D["drawn"] if isinstance(D, dict) and "drawn" in D else D
    rep = dict(added=0, already_same=0, conflicts=[], no_roster_name=[], by_number={})
    # Index only named entries, so frames with no drawn names are skipped.
    by_frame = {}
    for (fi, tid), v in drawn.items():
        if v is not None:
            num = label_of(v)
            if num is not None:
                names = by_frame.get(fi)
                if names is None:
                    by_frame[fi] = {tid: num}
                else:
                    names[tid] = num
    for f in T["frames"]:
        fi = f["win_frame"]
        names = by_frame.get(fi)
        if names is None:
            continue
        get = names.get
        for t in f["tracks"]:
            num = get(t["track_id"])
            if num is None:
                continue
            shown = _shown_number(t)
            if shown == num:
                rep["already_same"] += 1
                continue
            if shown is not None:
                rep["conflicts"].append([fi, t["track_id"], shown, num])
                continue
            if t.get("team") != "A" or t.get("staff"):
                continue
            who = roster.get(num)
            if who is None or who[1] not in (None, "A"):
                rep["no_roster_name"].append([fi, t["track_id"], num])
                continue
            t["roster_confirmed"] = True
            t["confirmed_jersey"] = num
            t["roster_profile"] = dict(jersey_number=num, player_name=who[0], team="A")
            t["drawn_name_source"] = "drawn_names_to_tracks"
            rep["added"] += 1
            rep["by_number"][num] = rep["by_number"].get(num, 0) + 1
    rep["conflicts"] = rep["conflicts"][:50]
    rep["no_roster_name"] = rep["no_roster_name"][:50]
    return rep
