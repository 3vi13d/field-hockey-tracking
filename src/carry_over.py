#!/usr/bin/env python3
"""Carry a confirmed jersey name across a short track break.

Forward handoff: a named team-A piece ends and a bare team-A piece starts in the
same place within a short gap. Edge exit and re-entry allow a longer gap when
both pieces meet a frame edge. Backward handoff covers a bare piece that ends
just before a named piece starts in the same place.

Guards: no other unnamed team-A player near the handoff spot; the named player
is not seen elsewhere in between; partial or clean digit reads on the bare piece
must be consistent with the candidate number (they only narrow, never name); a
split made for a number or appearance change is never crossed; a name is drawn
at most once per frame; the roster may only veto.

python src/carry_over.py --state identity.json --out identity_carried.json
"""
from __future__ import annotations

import argparse

import safe_output
import json
import math
from collections import Counter, defaultdict

from split_tracks import HEIGHT_M, label_of, roster_numbers

GAP_FWD = 20
GAP_BACK = 10
GAP_EDGE = 75
DIST_M = 3.0
NEAR_M = 3.0
EDGE_PX = 12
EDGE_DIST_M = 8.0
PASSES = 2
READ_CONF = 0.6


def reads_consistent(full, part, num):
    """Partial or full digit reads on the bare piece must fit the candidate."""
    full = Counter(full or {})
    part = Counter(part or {})
    num = str(num)
    if full:
        top, n = full.most_common(1)[0]
        if n >= 2 and top != num:
            return False
    if part:
        top, n = part.most_common(1)[0]
        if n >= 2 and top not in num:
            return False
        # Partial digits only narrow. A repeated lone digit is not evidence for a
        # two-digit candidate unless the full candidate was also read on this piece.
        if n >= 2 and len(num) == 2 and full.get(num, 0) == 0:
            return False
    return True


def piece_digit_counts(reads, tid, frames, min_conf=READ_CONF):
    full = Counter()
    part = Counter()
    for fi in frames:
        for txt, cf in reads.get((tid, fi)) or []:
            if cf < min_conf:
                continue
            txt = str(txt)
            if not txt.isdigit():
                continue
            if len(txt) == 2:
                full[txt] += 1
            elif len(txt) == 1:
                part[txt] += 1
    return dict(full), dict(part)


def build_piece_cache(pieces, drawn, present, team_a, reads):
    out = []
    for p in pieces:
        tid = p["tid"]
        fr = [fi for fi in p["frames"] if (fi, tid) in present]
        counts = Counter(label_of(drawn.get((fi, tid))) for fi in p["frames"])
        named = [(k, v) for k, v in counts.items() if k]
        name = max(named, key=lambda z: z[1])[0] if named else None
        ntam = sum(1 for fi in fr if (fi, tid) in team_a)
        full, part = piece_digit_counts(reads, tid, p["frames"])
        out.append(dict(frames=fr, name=name, team_n=ntam, full=full, part=part))
    return out


def index_boxes(tracks, team="A", frame_size=(1920, 1080), pitch_at=None):
    """Index presence, team, edge and pitch (or image-foot) position per box."""
    w, _h = frame_size
    present = set()
    team_a = set()
    edge = set()
    pos = {}
    heights = {}
    team_in_frame = defaultdict(list)
    conf = {}
    frames = tracks["frames"] if isinstance(tracks, dict) else tracks
    for idx, f in enumerate(frames):
        fi = int(f.get("win_frame", f.get("frame", idx)))
        for t in f.get("tracks", []):
            if t.get("staff"):
                continue
            tid = t["track_id"]
            bb = t["bbox"]
            present.add((fi, tid))
            conf[(fi, tid)] = float(t.get("conf", 1))
            foot = ((bb[0] + bb[2]) / 2.0, float(bb[3]))
            heights[(fi, tid)] = max(1.0, float(bb[3] - bb[1]))
            if pitch_at and (fi, tid) in pitch_at:
                pos[(fi, tid)] = tuple(pitch_at[(fi, tid)])
            else:
                pos[(fi, tid)] = foot
            if bb[0] <= EDGE_PX or bb[2] >= w - EDGE_PX:
                edge.add((fi, tid))
            if t.get("team") == team:
                team_a.add((fi, tid))
                team_in_frame[fi].append(tid)
    return dict(present=present, team_a=team_a, edge=edge, pos=pos, heights=heights,
                team_in_frame=team_in_frame, conf=conf, use_pitch=bool(pitch_at))


def carry_over_names(pieces, drawn, split_log, tracks, reads, roster=None, team="A",
                     pitch_at=None, passes=PASSES, frame_size=(1920, 1080)):
    roster = roster_numbers(roster) if roster is not None else None
    drawn = dict(drawn)
    boxes = index_boxes(tracks, team=team, frame_size=frame_size, pitch_at=pitch_at)
    pos = boxes["pos"]
    heights = boxes["heights"]
    team_a = boxes["team_a"]
    edge = boxes["edge"]
    team_in_frame = boxes["team_in_frame"]
    present = boxes["present"]
    use_pitch = boxes["use_pitch"]

    def dist_m(p, q, fi_a, tid_a, fi_b, tid_b):
        raw = math.hypot(p[0] - q[0], p[1] - q[1])
        if use_pitch:
            return raw
        h = 0.5 * (heights.get((fi_a, tid_a), 1.0) + heights.get((fi_b, tid_b), 1.0))
        return raw / h * HEIGHT_M

    cache = build_piece_cache(pieces, drawn, present, team_a, reads)
    info = []
    for i, p in enumerate(pieces):
        pc = cache[i]
        fr = pc["frames"]
        info.append(dict(i=i, tid=p["tid"], frames=fr, name=pc["name"],
                         team=bool(fr) and pc["team_n"] / len(fr) >= 0.8))

    cuts = defaultdict(list)
    for row in split_log or []:
        for c in row.get("cuts") or []:
            cuts[row["tid"]].append((c["frame"], c["reason"]))

    lab = {}
    for k, v in drawn.items():
        lab_v = label_of(v)
        if lab_v is not None:
            lab[k] = lab_v
    by_frame_labels = defaultdict(set)
    label_frames = defaultdict(list)
    for (fi, tid), lab_v in lab.items():
        by_frame_labels[fi].add(lab_v)
        label_frames[lab_v].append((fi, tid))

    track_pieces = defaultdict(list)
    for x in info:
        track_pieces[x["tid"]].append(x)
    for tid in track_pieces:
        track_pieces[tid].sort(key=lambda z: pieces[z["i"]]["start"])
    base_piece_name = {x["i"]: cache[x["i"]]["name"] for x in info}

    def split_guard(x, num):
        for e in track_pieces[x["tid"]]:
            if pieces[e["i"]]["start"] >= pieces[x["i"]]["start"]:
                break
            en = base_piece_name[e["i"]]
            if en is not None and en != num:
                return True
        return False

    named_pieces = [x for x in info if x["name"] and x["team"] and x["frames"]]
    bare_pieces = [x for x in info if not x["name"] and x["team"] and x["frames"]]

    def others_near(fi, spot, exclude):
        n = 0
        for tid in team_in_frame.get(fi, ()):
            if tid in exclude:
                continue
            if lab.get((fi, tid)) is not None:
                continue
            q = pos.get((fi, tid))
            if q is not None and dist_m(q, spot, fi, tid, fi, tid) <= NEAR_M:
                n += 1
        return n

    def seen_elsewhere(num, src_tid, f_from, f_to, spot_a, spot_b):
        for fi, tid in label_frames.get(num, ()):
            if f_from < fi < f_to and tid != src_tid:
                return True
        for fi in range(f_from + 1, f_to):
            q = pos.get((fi, src_tid))
            if q is None:
                continue
            abx = spot_b[0] - spot_a[0]
            aby = spot_b[1] - spot_a[1]
            length = abx * abx + aby * aby
            u = 0.0 if length == 0 else min(1.0, max(0.0, ((q[0] - spot_a[0]) * abx + (q[1] - spot_a[1]) * aby) / length))
            proj = (spot_a[0] + u * abx, spot_a[1] + u * aby)
            if dist_m(q, proj, fi, src_tid, fi, src_tid) > NEAR_M:
                return True
        return False

    def crosses_identity_split(a, b):
        if a["tid"] != b["tid"]:
            return False
        lo, hi = sorted([a["frames"][-1], b["frames"][0]])
        return any(lo < f <= hi and r in ("number", "appearance") for f, r in cuts.get(a["tid"], []))

    applied = []
    log = []
    done = set()
    for pass_i in range(passes):
        proposals = defaultdict(list)
        by_end = defaultdict(list)
        by_start = defaultdict(list)
        for y in named_pieces:
            by_end[y["frames"][-1]].append(y)
            by_start[y["frames"][0]].append(y)
        for x in bare_pieces:
            if x["i"] in done:
                continue
            s_f, e_f = x["frames"][0], x["frames"][-1]
            p_start, p_end = pos.get((s_f, x["tid"])), pos.get((e_f, x["tid"]))
            near = []
            seen_y = set()
            for f in range(s_f - GAP_EDGE, s_f + 6):
                for y in by_end.get(f, ()):
                    if y["i"] not in seen_y:
                        seen_y.add(y["i"])
                        near.append(y)
            for f in range(e_f - 5, e_f + GAP_BACK + 1):
                for y in by_start.get(f, ()):
                    if y["i"] not in seen_y:
                        seen_y.add(y["i"])
                        near.append(y)
            for y in near:
                ys, ye = y["frames"][0], y["frames"][-1]
                num = y["name"]
                if roster is not None and num not in roster:
                    continue
                kind = None
                gap = s_f - ye
                f_from = f_to = None
                spot_a = spot_b = None
                if p_start is not None and -5 <= gap:
                    q = pos.get((ye, y["tid"]))
                    if q is not None:
                        d = dist_m(q, p_start, ye, y["tid"], s_f, x["tid"])
                        if gap <= GAP_FWD and d <= DIST_M:
                            kind = "forward"
                        elif (d <= EDGE_DIST_M and GAP_FWD < gap <= GAP_EDGE
                              and (ye, y["tid"]) in edge and (s_f, x["tid"]) in edge):
                            kind = "edge"
                        if kind:
                            f_from, f_to = min(ye, s_f), max(ye, s_f)
                            spot_a, spot_b = q, p_start
                if kind is None and p_end is not None:
                    gap_b = ys - e_f
                    if -5 <= gap_b <= GAP_BACK:
                        q = pos.get((ys, y["tid"]))
                        if q is not None and dist_m(q, p_end, ys, y["tid"], e_f, x["tid"]) <= DIST_M:
                            kind = "backward"
                            f_from, f_to = min(e_f, ys), max(e_f, ys)
                            spot_a, spot_b = p_end, q
                if kind is None:
                    continue
                why = []
                pc = cache[x["i"]]
                if crosses_identity_split(y, x):
                    why.append("crosses number/appearance split")
                if split_guard(x, num):
                    why.append("later piece of a track whose earlier piece has another name")
                if not reads_consistent(pc["full"], pc["part"], num):
                    why.append("digit reads disagree")
                check_fi = s_f if kind != "backward" else e_f
                check_spot = spot_b if kind != "backward" else spot_a
                if others_near(check_fi, check_spot, {x["tid"], y["tid"]}):
                    why.append("other unnamed teammate nearby")
                if f_to - f_from > 1 and seen_elsewhere(num, y["tid"], f_from, f_to, spot_a, spot_b):
                    why.append("named player seen elsewhere")
                log.append(dict(pass_i=pass_i, piece=x["i"], tid=x["tid"], start=x["frames"][0],
                                src_piece=y["i"], src_tid=y["tid"], num=num, kind=kind, rejected=why))
                if not why:
                    proposals[x["i"]].append((num, kind, y["i"]))

        newly = []
        for pi, props in proposals.items():
            nums = {p[0] for p in props}
            if len(nums) != 1:
                continue
            num = nums.pop()
            x = info[pi]
            n = 0
            for fi in pieces[pi]["frames"]:
                key = (fi, x["tid"])
                if key in drawn or (fi, x["tid"]) not in team_a:
                    continue
                if num in by_frame_labels[fi]:
                    continue
                drawn[key] = (num, "carry_" + props[0][1])
                by_frame_labels[fi].add(num)
                n += 1
            if n == 0:
                continue
            newly.append(pi)
            applied.append(dict(piece=pi, tid=x["tid"], start=pieces[pi]["start"], end=pieces[pi]["end"],
                                num=num, kinds=sorted({p[1] for p in props}), frames_named=n, pass_i=pass_i))
            cache[pi]["name"] = num
            info[pi]["name"] = num
        done.update(newly)
        if not newly or pass_i == passes - 1:
            break
        lab.clear()
        for k, v in drawn.items():
            lab_v = label_of(v)
            if lab_v is not None:
                lab[k] = lab_v
        by_frame_labels.clear()
        label_frames.clear()
        for (fi, tid), lab_v in lab.items():
            by_frame_labels[fi].add(lab_v)
            label_frames[lab_v].append((fi, tid))
        refreshed = []
        for y in info:
            if not y["team"] or not y["frames"]:
                continue
            counts = Counter(lab.get((fi, y["tid"])) for fi in pieces[y["i"]]["frames"])
            named = [(k, v) for k, v in counts.items() if k]
            if named:
                yy = dict(y)
                yy["name"] = max(named, key=lambda z: z[1])[0]
                refreshed.append(yy)
        named_pieces = refreshed
        bare_pieces = [x for x in bare_pieces if x["i"] not in done]

    return drawn, applied, log


def apply_carry_over(state, tracks, reads, roster=None, team="A", pitch_at=None, passes=PASSES):
    drawn, applied, log = carry_over_names(
        state["pieces"], state["drawn"], state.get("split_log"), tracks, reads,
        roster=roster, team=team, pitch_at=pitch_at, passes=passes,
    )
    out = dict(state)
    out["drawn"] = drawn
    out["carry_applied"] = applied
    out["carry_log"] = log
    names = dict(state.get("names") or {})
    for row in applied:
        names[row["piece"]] = row["num"]
    out["names"] = names
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--reads", required=True)
    ap.add_argument("--pieces", required=True)
    ap.add_argument("--roster", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing an existing --out file; the old file is backed up first")
    a = ap.parse_args()
    safe_output.check_write(a.out, a.overwrite)
    from split_tracks import parse_reads
    tracks = json.load(open(a.tracks))
    reads = parse_reads(json.load(open(a.reads)))
    doc = json.load(open(a.pieces))
    roster = json.load(open(a.roster)) if a.roster else None
    drawn = {}
    for k, v in (doc.get("drawn") or {}).items():
        fi, tid = k.split(":")
        drawn[(int(fi), int(tid))] = (str(v[0]), v[1] if isinstance(v, list) and len(v) > 1 else None)
    names = {int(k): v for k, v in (doc.get("names") or {}).items()}
    state = dict(pieces=doc["pieces"], drawn=drawn, names=names, split_log=doc.get("split_log") or [])
    result = apply_carry_over(state, tracks, reads, roster=roster)
    payload = dict(
        drawn={f"{fi}:{tid}": [label_of(v), v[1] if isinstance(v, tuple) else None]
               for (fi, tid), v in result["drawn"].items()},
        applied=result["carry_applied"],
    )
    json.dump(payload, safe_output.guarded_open(a.out, "w", a.overwrite), indent=1)
    print(json.dumps(dict(applied=len(result["carry_applied"]))))


if __name__ == "__main__":
    main()
