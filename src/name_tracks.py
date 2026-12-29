#!/usr/bin/env python3
"""Name team tracks: split mixed identities, confirm jerseys, carry names, rejoin pan cuts.

python src/name_tracks.py --tracks tracks.json --reads reads.json --out named.json \\
    [--kit kit.json] [--roster roster.json] [--team A]
"""
from __future__ import annotations

import argparse

import safe_output
import json

from camera_pan import apply_camera_pan
from carry_over import apply_carry_over
from single_digit import confirm_single_digits
from split_tracks import label_of, parse_reads, split_and_name


def _drawn_json(drawn):
    return {f"{fi}:{tid}": [label_of(v), v[1] if isinstance(v, tuple) and len(v) > 1 else None]
            for (fi, tid), v in drawn.items()}


def name_tracks(tracks, reads, kit=None, roster=None, team="A", team_lookup=None):
    parsed = parse_reads(reads)
    state = split_and_name(tracks, parsed, kit=kit, roster=roster, team=team)
    state = confirm_single_digits(state, tracks, parsed, kit=kit, roster=roster, team=team, team_lookup=team_lookup)
    state = apply_carry_over(state, tracks, parsed, roster=roster, team=team)
    state = apply_camera_pan(state, tracks, team=team)
    return state


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--reads", required=True)
    ap.add_argument("--kit", default=None)
    ap.add_argument("--roster", default=None)
    ap.add_argument("--team", default="A")
    ap.add_argument("--team-lookup", default=None, help="per-piece shirt and sock decisions from the offline team gate")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing an existing --out file; the old file is backed up first")
    a = ap.parse_args()
    safe_output.check_write(a.out, a.overwrite)
    tracks = json.load(open(a.tracks))
    reads = json.load(open(a.reads))
    kit = json.load(open(a.kit)) if a.kit else {}
    roster = json.load(open(a.roster)) if a.roster else None
    team_lookup = json.load(open(a.team_lookup))["pieces"] if a.team_lookup else None
    state = name_tracks(tracks, reads, kit=kit, roster=roster, team=a.team, team_lookup=team_lookup)
    payload = dict(
        pieces=state["pieces"],
        names={str(k): v for k, v in state["names"].items()},
        drawn=_drawn_json(state["drawn"]),
        split_log=state["split_log"],
        reasons=state.get("reasons"),
        single_digit_named=state.get("single_digit_named"),
        carry_applied=state.get("carry_applied"),
        pan_applied=state.get("pan_applied"),
        dups_after=state.get("dups_after"),
    )
    json.dump(payload, safe_output.guarded_open(a.out, "w", a.overwrite), indent=1)
    print(json.dumps(dict(pieces=len(state["pieces"]), drawn=len(state["drawn"]),
                          carry=len(state.get("carry_applied") or []),
                          pan=len(state.get("pan_applied") or []))))


if __name__ == "__main__":
    main()
