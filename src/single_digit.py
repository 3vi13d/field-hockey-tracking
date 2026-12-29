#!/usr/bin/env python3
"""Confirm single-digit jersey names only on clean unnamed pieces.

A piece is eligible when pipeline signals say it holds one team-A player:
high detection confidence, consistent kit colour, few overlaps, and no internal
identity split. When a per-game team lookup is supplied, both shirt and socks
must confirm the team; this replaces the fixed white-fraction check. Single-digit confirmation uses a cache of those signals so the
apply step does not rescan tracks.

Partial-read guard: a lone digit is never confirmed when the same piece also
has a two-digit read that contains that digit (for example "14" read as "4").
A lone digit is also refused when the roster has a two-digit number containing
it and the piece never produced a matching two-digit read.

python src/single_digit.py --pieces pieces.json --tracks tracks.json --reads reads.json \\
    --kit kit.json --roster roster.json --out drawn.json [--cache signal_cache.json]
"""
from __future__ import annotations

import argparse

import safe_output
import json
from collections import Counter, defaultdict

import numpy as np

from split_tracks import CLEAN, label_of, parse_kit, parse_reads, roster_numbers

CONF_MIN = 0.634
KIT_MIN = 0.062
WHITE_FRAC_MAX = 0.045
N_OTHER_MAX = 10
IOU_OTHER = 0.10
EDGE_PX = 2
KIT_WHITE = 0.28
SINGLE_CONF = 0.80
SINGLE_MIN_READS = 2


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    bb = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(1e-6, aa + bb - inter)


def clipped(bb, w=1920, h=1080):
    return bb[0] <= EDGE_PX or bb[2] >= w - EDGE_PX or bb[1] <= EDGE_PX or bb[3] >= h - EDGE_PX


def clean(sig):
    reasons = []
    if sig["team_frac"] < 1.0:
        reasons.append("not all team_a")
    if sig["conf_med"] is None or sig["conf_med"] < CONF_MIN:
        reasons.append("low detection confidence")
    if sig["kit_med"] is None or sig["kit_med"] < KIT_MIN:
        reasons.append("kit not consistent")
    if "team_check" in sig:
        check = sig["team_check"]
        if check.get("shirt") != check["team"] or check.get("sock") != check["team"]:
            reasons.append("shirt and socks not both confirmed for team")
    elif sig["frac_white"] is not None and sig["frac_white"] > WHITE_FRAC_MAX:
        reasons.append("kit white fraction high")
    if sig["n_other"] > N_OTHER_MAX:
        reasons.append("overlaps many other players")
    if sig["internal_cuts"]:
        reasons.append("internal split " + ",".join(sig["internal_cuts"]))
    return (not reasons), reasons


def _digit_reads(reads, tid, frames, min_conf=0.55):
    out = []
    for fi in frames:
        for txt, cf in reads.get((tid, fi)) or []:
            txt = str(txt)
            if txt.isdigit() and cf >= min_conf:
                out.append((fi, txt, cf))
    return out


def partial_digit_conflict(digit, piece_reads, roster=None):
    """True when a lone digit is a partial read of a two-digit number on this piece."""
    digit = str(digit)
    two = [txt for _, txt, _ in piece_reads if len(txt) == 2]
    if any(digit in txt for txt in two):
        return True
    if roster:
        supers = [n for n in roster if len(str(n)) == 2 and digit in str(n)]
        if supers and not any(txt in supers for txt in two):
            # Roster has 14, piece only ever produced "4": treat as a partial unless
            # the roster also lists the single digit itself and no two-digit rival was read.
            if digit not in {str(n) for n in roster}:
                return True
    return False


def choose_single_digit(piece_reads, roster=None):
    """Return a single digit, or None when evidence is weak or looks like a partial two-digit read."""
    ones = [(txt, cf) for _, txt, cf in piece_reads if len(txt) == 1 and cf >= SINGLE_CONF]
    if len(ones) < SINGLE_MIN_READS:
        return None
    counts = Counter(txt for txt, _ in ones)
    digit, n = counts.most_common(1)[0]
    if n < SINGLE_MIN_READS:
        return None
    if roster and digit not in {str(x) for x in roster}:
        return None
    if partial_digit_conflict(digit, piece_reads, roster=roster):
        return None
    two = [txt for _, txt, _ in piece_reads if len(txt) == 2]
    if two:
        return None
    return digit


def build_signal_cache(pieces, names, tracks, reads, kit=None, split_log=None, team="A",
                       frame_size=(1920, 1080)):
    """Per unnamed piece: chosen digit, clean-track signals, and per-frame flags."""
    reads = reads if reads and isinstance(next(iter(reads), None), tuple) else parse_reads(reads or {})
    kit_raw = kit or {}
    kit_lookup = {}
    if kit_raw:
        sample = next(iter(kit_raw))
        if isinstance(sample, str):
            for k, v in kit_raw.items():
                kit_lookup[k] = v if isinstance(v, (list, tuple)) else [float(v), float(v)]
        else:
            parsed = parse_kit(kit_raw)
            for tid, rows in parsed.items():
                for fi, score in rows:
                    kit_lookup[f"{fi}:{tid}"] = [score, score]

    frames = {int(f.get("win_frame", f.get("frame", i))): f.get("tracks", [])
              for i, f in enumerate(tracks["frames"] if isinstance(tracks, dict) else tracks)}
    idx = {}
    for fi, ts in frames.items():
        for t in ts:
            idx[(fi, t["track_id"])] = t

    cuts_by = defaultdict(list)
    for row in split_log or []:
        for c in row.get("cuts") or []:
            cuts_by[row["tid"]].append(c)

    w, h = frame_size
    cache = {}
    for piece_i, piece in enumerate(pieces):
        if names.get(piece_i) not in (None, "") and names.get(str(piece_i)) not in (None, ""):
            continue
        tid = piece["tid"]
        piece_reads = _digit_reads(reads, tid, piece["frames"])
        digit = choose_single_digit(piece_reads, roster=None)
        if digit is None:
            continue
        confs, kits, scores = [], [], []
        others = set()
        team_n = n = 0
        frame_flags = []
        for fi in piece["frames"]:
            t = idx.get((fi, tid))
            if not t:
                frame_flags.append([fi, False, False])
                continue
            n += 1
            is_team = t.get("team") == team
            if is_team:
                team_n += 1
            confs.append(t.get("conf") or 0)
            rec = kit_lookup.get(f"{fi}:{tid}")
            if rec:
                kits.append(float(rec[1] if len(rec) > 1 else rec[0]))
                scores.append(float(rec[0]))
            best = 0.0
            bid = None
            for o in frames.get(fi) or []:
                if o["track_id"] == tid:
                    continue
                v = iou(t["bbox"], o["bbox"])
                if v > best:
                    best = v
                    bid = o["track_id"]
            if best >= IOU_OTHER and bid is not None:
                others.add(bid)
            frame_flags.append([fi, is_team, bool(clipped(t["bbox"], w=w, h=h))])
        start, end = piece["start"], piece["end"]
        internal = [c["reason"] for c in cuts_by.get(tid, [])
                    if start < c["frame"] <= end and c["reason"] != "gap"]
        cache[str(piece_i)] = {
            "digit": digit,
            "conf_med": None if not confs else float(np.median(confs)),
            "kit_med": None if not kits else float(np.median(kits)),
            "frac_white": None if not scores else float(np.mean([s > KIT_WHITE for s in scores])),
            "n_other": len(others),
            "team_frac": team_n / max(n, 1),
            "internal_cuts": internal,
            "frames": frame_flags,
            "piece_reads": [[fi, txt, cf] for fi, txt, cf in piece_reads],
        }
    return cache


def apply_single_digit(drawn, pieces, names, cache, roster=None, team_lookup=None, team="A"):
    """Draw a clean single-digit name on unnamed boxes. Existing labels are never changed."""
    roster = roster_numbers(roster) if roster is not None else None
    if team_lookup is not None:
        checked = {}
        for key, sig in cache.items():
            piece = pieces[int(key)]
            entry = team_lookup.get(str(key)) or {}
            if entry and (entry.get("tid"), entry.get("start"), entry.get("end")) != (
                    piece["tid"], piece["start"], piece["end"]):
                raise ValueError("team lookup does not match piece " + str(key))
            checked[key] = dict(sig, team_check=dict(shirt=entry.get("shirt"), sock=entry.get("sock"), team=team))
        cache = checked
    drawn = dict(drawn)
    by_frame = defaultdict(set)
    for (fi, tid), v in drawn.items():
        lab = label_of(v)
        if lab is not None:
            by_frame[fi].add(lab)
    named, rejected = [], []
    for key, sig in cache.items():
        piece_i = int(key)
        current = names.get(piece_i, names.get(str(piece_i)))
        if current not in (None, ""):
            continue
        digit = sig["digit"]
        piece = pieces[piece_i]
        piece_reads = [(r[0], r[1], r[2]) for r in sig.get("piece_reads") or []]
        if roster is not None and digit not in roster:
            rejected.append({"piece": piece_i, "tid": piece["tid"], "digit": digit, "reasons": ["digit not on roster"]})
            continue
        if partial_digit_conflict(digit, piece_reads, roster=roster):
            rejected.append({"piece": piece_i, "tid": piece["tid"], "digit": digit,
                             "reasons": ["partial two-digit read"]})
            continue
        ok, reasons = clean(sig)
        if not ok:
            rejected.append({"piece": piece_i, "tid": piece["tid"], "digit": digit, "reasons": reasons})
            continue
        nset = 0
        skipped_edge = 0
        skipped_clash = 0
        for fi, is_team, is_clipped in sig["frames"]:
            keyf = (fi, piece["tid"])
            if keyf in drawn:
                continue
            if not is_team:
                continue
            if is_clipped:
                skipped_edge += 1
                continue
            if digit in by_frame[fi]:
                skipped_clash += 1
                continue
            drawn[keyf] = (digit, "single_digit_clean")
            by_frame[fi].add(digit)
            nset += 1
        named.append({"piece": piece_i, "tid": piece["tid"], "digit": digit, "frames_named": nset,
                      "skipped_edge": skipped_edge, "skipped_clash": skipped_clash,
                      "start": piece["start"], "end": piece["end"]})
        if nset:
            names[piece_i] = digit
    return drawn, names, named, rejected


def confirm_single_digits(split_result, tracks, reads, kit=None, roster=None, team="A", cache=None, team_lookup=None):
    names = dict(split_result["names"])
    if cache is None:
        cache = build_signal_cache(
            split_result["pieces"], names, tracks, reads, kit=kit,
            split_log=split_result.get("split_log"), team=team,
        )
    drawn, names, named, rejected = apply_single_digit(
        split_result["drawn"], split_result["pieces"], names, cache, roster=roster,
        team_lookup=team_lookup, team=team,
    )
    out = dict(split_result)
    out["drawn"] = drawn
    out["names"] = names
    out["single_digit_named"] = named
    out["single_digit_rejected"] = rejected
    out["signal_cache"] = cache
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pieces", required=True, help="JSON written by split_tracks.py")
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--reads", required=True)
    ap.add_argument("--kit", default=None)
    ap.add_argument("--roster", default=None)
    ap.add_argument("--cache", default=None, help="optional signal cache JSON to read or write")
    ap.add_argument("--team-lookup", default=None,
                    help='JSON {"pieces": {"<index>": {"tid", "start", "end", "shirt", "sock"}}} from the offline team gate')
    ap.add_argument("--team", default="A")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing an existing --out file; the old file is backed up first")
    a = ap.parse_args()
    safe_output.check_write(a.out, a.overwrite)
    pieces_doc = json.load(open(a.pieces))
    tracks = json.load(open(a.tracks))
    reads = parse_reads(json.load(open(a.reads)))
    kit = json.load(open(a.kit)) if a.kit else {}
    roster = json.load(open(a.roster)) if a.roster else None
    pieces = pieces_doc["pieces"]
    names = {int(k): v for k, v in (pieces_doc.get("names") or {}).items()}
    drawn = {}
    for k, v in (pieces_doc.get("drawn") or {}).items():
        fi, tid = k.split(":")
        drawn[(int(fi), int(tid))] = (str(v[0]), v[1] if isinstance(v, list) and len(v) > 1 else "piece_confirmed")
    cache = None
    if a.cache:
        try:
            cache = json.load(open(a.cache))
        except FileNotFoundError:
            cache = None
    split_result = dict(pieces=pieces, names=names, drawn=drawn, split_log=pieces_doc.get("split_log") or [])
    team_lookup = json.load(open(a.team_lookup))["pieces"] if a.team_lookup else None
    result = confirm_single_digits(split_result, tracks, reads, kit=kit, roster=roster, team=a.team,
                                   cache=cache, team_lookup=team_lookup)
    if a.cache:
        safe_output.check_write(a.cache, a.overwrite)
        json.dump(result["signal_cache"], safe_output.guarded_open(a.cache, "w", a.overwrite))
    payload = dict(
        drawn={f"{fi}:{tid}": [label_of(v), v[1] if isinstance(v, tuple) else None]
               for (fi, tid), v in result["drawn"].items()},
        named=result["single_digit_named"],
        rejected=result["single_digit_rejected"],
    )
    json.dump(payload, safe_output.guarded_open(a.out, "w", a.overwrite), indent=1)
    print(json.dumps(dict(named=len(result["single_digit_named"]), rejected=len(result["single_digit_rejected"]))))


if __name__ == "__main__":
    main()
