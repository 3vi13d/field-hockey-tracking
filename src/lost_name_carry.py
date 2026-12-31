"""v6.19c lost-name carry, applied on top of combined v6.19.

The offline pass finds named players whose name disappears at a crossing or occlusion,
compares shoe, sock and hair colours, and saves only strong, unambiguous carries.
The timed stage applies those saved carries. No track, frame or game is special-cased.
"""
import bisect
import hashlib
import math
from collections import Counter, defaultdict

import numpy as np

import crossing_correction as cc

WINDOW = cc.WINDOW
MARGIN = 0.75          # standardised appearance distance between best and next candidate
MIN_SOURCE = 5         # frames: ignore very short named runs


def signature(out):
    h = hashlib.sha256()
    h.update(cc._pieces_signature(out["pieces"]).encode())
    h.update(repr(out["drawn"]).encode())
    return h.hexdigest()


def _parts(a, b):
    return [p for p in range(3) if np.isfinite(a[p, 1:]).all() and np.isfinite(b[p, 1:]).all()]


def _near(a, b, limit=1.0):
    h = ((a[3] - a[1]) + (b[3] - b[1])) / 2.0
    if h <= 0:
        return False
    dx = ((a[0] + a[2]) - (b[0] + b[2])) / 2.0
    dy = ((a[1] + a[3]) - (b[1] + b[3])) / 2.0
    return math.hypot(dx, dy) <= limit * h


def _team_a(boxes, f, tid):
    b = boxes.get((f, tid))
    return b is not None and b[0] == "A" and not b[2]


def build_carries(out, base_D, cache, reads, roster, single=None, kit_blocked=()):
    """Offline: return carries from the combined v6.19 output `out`.

    base_D is the v6.16d input; explicit empty labels there were removed by its kit gate.
    kit_blocked contains (frame, tid) boxes whose v6.16d kit decision rejected team A.
    """
    ix = cc.Index(cache)
    model = ix.model
    boxes = cache["boxes"]
    drawn = out["drawn"]
    pieces = out["pieces"]
    piece_of = out["piece_of"]
    if not isinstance(reads, cc.ReadIndex):
        reads = cc.ReadIndex(reads)
    strong = float(model["distinct"])

    by_tid = defaultdict(list)
    for p in pieces:
        by_tid[p["tid"]].extend(p["frames"])
    for fs in by_tid.values():
        fs.sort()
    by_frame = defaultdict(list)
    for (f, tid) in boxes:
        by_frame[f].append(tid)
    holders = defaultdict(set)
    for (f, tid), v in drawn.items():
        if v is not None:
            holders[(f, cc.label_of(v))].add(tid)

    def summary(tid, fs):
        return cc.summarize(ix.features, tid, [f for f in fs if
                            (f, tid) in ix.features and (f, tid) not in ix.geo.occluded])

    losses = []
    for tid, fs in sorted(by_tid.items()):
        i = 0
        while i < len(fs):
            name = cc.label_of(drawn.get((fs[i], tid)))
            if name is None:
                i += 1
                continue
            j = i + 1
            while (j < len(fs) and fs[j] - fs[j - 1] <= WINDOW
                   and cc.label_of(drawn.get((fs[j], tid))) == name):
                j += 1
            nxt = fs[j] if j < len(fs) else None
            if nxt is not None and cc.label_of(drawn.get((nxt, tid))) == name:
                # Same name resumes after a gap; only a different piece could need it.
                i = j
                continue
            if j - i >= MIN_SOURCE:
                losses.append((fs[j - 1], tid, name, fs[i:j], nxt))
            i = j
    losses.sort(key=lambda x: (x[0], x[1]))

    proposals = []
    rejected = Counter()

    def reject(why):
        rejected[why] += 1

    for last, tid, name, run, nxt in losses:
        enc = [e for e in ix.encounter_list(tid)
               if e["start"] <= last + cc.MERGE_GAP and e["end"] >= last - WINDOW]
        e = min(enc, key=lambda e: (0 if e["start"] <= last + 1 <= e["end"] + 1
                                    else min(abs(e["start"] - last), abs(e["end"] - last)), e["start"])) if enc else None
        if e is not None:
            es, ee = e["start"], e["end"]
            partners = set(e["others"])
        else:
            es, ee = last, last
            partners = set()

        # A tracker may also end one track under occlusion and start another nearby.
        nearby = set()
        anchor = None
        for f in reversed(run):
            if last - f > WINDOW:
                break
            b = boxes.get((f, tid))
            if b is not None and b[1] >= cc.CONF_MIN:
                anchor = b[3]
                break
        if anchor is not None:
            for f in range(last + 1, min(max(ee, last) + 1, last + WINDOW) + WINDOW, cc.STEP):
                for o in by_frame.get(f, ()):
                    if o == tid or o in partners:
                        continue
                    pi = piece_of.get((o, f))
                    if pi is None:
                        continue
                    p = pieces[pi]
                    # Only tracks that begin around the loss are candidate continuations.
                    if es - cc.MERGE_GAP <= p["start"] <= last + WINDOW and _near(anchor, boxes[(f, o)][3]):
                        nearby.add(o)
        if e is None:
            track_gap = nxt is not None and nxt - last > cc.MERGE_GAP
            if not (track_gap or nearby):
                reject("no crossing or occlusion")
                continue

        ref_end = min(last, es - 1)
        ref_frames = [f for f in run if ref_end - WINDOW < f <= ref_end]
        ref = summary(tid, ref_frames)
        if len(_parts(ref, ref)) < 2:
            ref_frames = [f for f in run if ref_end - 2 * WINDOW < f <= ref_end]
            ref = summary(tid, ref_frames)
        if len(_parts(ref, ref)) < 2:
            reject("insufficient appearance before loss")
            continue

        after = ee + 1 if ee <= last + WINDOW else last + 1
        sample_lo = last + 1
        sample_hi = max(after, last + 1) + WINDOW - 1

        cand_pieces = set()
        for o in sorted({tid} | partners | nearby):
            fs = by_tid.get(o, [])
            for f in fs[bisect.bisect_left(fs, sample_lo):bisect.bisect_right(fs, sample_hi)]:
                pi = piece_of.get((o, f))
                if pi is not None:
                    cand_pieces.add(pi)

        ranked = []
        for pi in sorted(cand_pieces):
            p = pieces[pi]
            o = p["tid"]
            fs = [f for f in p["frames"] if sample_lo <= f <= sample_hi]
            clean = [f for f in fs if f >= after]
            app = summary(o, clean)
            if len(_parts(ref, app)) < 2:
                app = summary(o, fs)
            common = _parts(ref, app)
            d = cc.distance(ref, app, model) if len(common) >= 2 else float("nan")
            ranked.append((d, pi, common))

        finite = sorted((r for r in ranked if math.isfinite(r[0])), key=lambda r: (r[0], r[1]))
        if not finite:
            reject("insufficient appearance after loss")
            continue
        d, pi, common = finite[0]
        if d > strong:
            reject("weak appearance match")
            continue
        p = pieces[pi]
        o = p["tid"]

        if len(finite) > 1:
            second = finite[1][0]
            if second - d < MARGIN or second < 1.5 * d:
                reject("ambiguous candidates")
                continue
        else:
            second = None

        # A direct crossing partner that is unnamed and has no usable appearance could
        # also be the player, so the choice would not be unambiguous.
        unknown = False
        for dd, qi, _ in ranked:
            if math.isfinite(dd):
                continue
            q = pieces[qi]
            if q["tid"] not in partners:
                continue
            visible = [f for f in q["frames"] if after <= f <= sample_hi and _team_a(boxes, f, q["tid"])
                       and boxes[(f, q["tid"])][1] >= cc.CONF_MIN]
            if len(visible) >= MIN_SOURCE and all(drawn.get((f, q["tid"])) is None for f in visible):
                unknown = True
        if unknown:
            reject("crossing partner without appearance")
            continue

        target = [f for f in p["frames"] if f >= last + 1]
        if not target:
            continue
        existing = {cc.label_of(drawn.get((f, o))) for f in target} - {None}
        if existing:
            reject("best candidate already named")
            continue
        if any((f, o) in kit_blocked for f in target):
            reject("kit gate")
            continue

        # Earlier stages split a track when its jersey number or appearance changed.
        # Appearance alone must not undo that decision on the same track.
        if o == tid:
            barrier = False
            for row in out.get("split_log", []):
                if row.get("tid") != o:
                    continue
                for cut in row.get("cuts") or []:
                    fr = cut.get("frame")
                    if fr is None or not (last <= fr <= target[0]):
                        continue
                    kinds = set(cut.get("kinds") or []) | {cut.get("reason"), cut.get("kind")}
                    if kinds & {"number", "read_switch", "cross_track_reads", "appearance", "crossing_appearance"}:
                        barrier = True
            if barrier:
                reject("existing identity split")
                continue

        # Any conflicting read vetoes the carry, except that a single digit may be noise
        # or a partial read unless it repeats. Check the whole receiving piece.
        contradict = defaultdict(set)
        support = set()
        full_conflict = False
        for f in cc._candidate_frames(o, p["frames"], reads):
            for txt, cf in (reads.get(f"{f}:{o}") or {}).get("reads", []):
                txt = str(txt)
                if not txt.isdigit() or cf < 0.55:
                    continue
                if txt == name:
                    support.add(f)
                elif len(name) == 2 and len(txt) == 1 and txt in name:
                    continue
                else:
                    contradict[txt].add(f)
                    if len(txt) == 2 and txt in roster:
                        full_conflict = True
        if full_conflict or any(len(fs) >= 2 for fs in contradict.values()):
            reject("conflicting jersey reads")
            continue

        # Stop before the target's appearance changes or the name appears on another box.
        stop = None
        start_check = max(after, target[0])
        for lo in range(start_check, target[-1] + 1, WINDOW):
            win = target[bisect.bisect_left(target, lo):bisect.bisect_left(target, lo + WINDOW)]
            app = summary(o, win)
            if len(_parts(ref, app)) >= 2:
                dd = cc.distance(ref, app, model)
                if math.isfinite(dd) and dd > model["threshold"]:
                    stop = lo
                    break

        # A carried name ends when the receiving piece meets another named player:
        # that later crossing can change who the track follows.
        other_crossing = None
        for ev in ix.geo.by_track.get(o, ()):
            partner = ev["b"] if ev["a"] == o else ev["a"]
            lo = max(ev["start"], target[0])
            hi = min(ev["end"], target[-1])
            for f in range(lo, hi + 1):
                other_name = cc.label_of(drawn.get((f, partner)))
                if other_name is not None and other_name != name:
                    other_crossing = lo if other_crossing is None else min(other_crossing, lo)
                    break
        if other_crossing is not None:
            stop = other_crossing if stop is None else min(stop, other_crossing)

        assign = []
        initial_clash = False
        for f in target:
            if stop is not None and f >= stop:
                break
            if holders.get((f, name)):
                if f < sample_hi:
                    initial_clash = True
                break
            key = (f, o)
            if not _team_a(boxes, f, o):
                continue
            bd = base_D["drawn"]
            if key in bd and bd[key] is None:
                # The base drew an explicit empty label: kit gate removed a name.
                continue
            assign.append(f)
        if initial_clash:
            reject("name still drawn elsewhere")
            continue
        if not assign:
            reject("no eligible frames")
            continue

        proposals.append(dict(source_tid=tid, lost_after=last, piece=pi, tid=o, name=str(name),
                              crossing=[es, ee], kind="crossing" if e is not None else "occlusion",
                              distance=round(float(d), 3),
                              next_distance=None if second is None else round(float(second), 3),
                              parts=[cc.PARTS[k] for k in common], frames=assign))

    # Different lost names choosing the same piece are ambiguous.
    conflicts = set()
    by_piece = defaultdict(list)
    for k, pr in enumerate(proposals):
        by_piece[pr["piece"]].append(k)
    for pi, ks in by_piece.items():
        if len({proposals[k]["name"] for k in ks}) > 1:
            conflicts.update(ks)

    carries = []
    used = {}
    used_name = {}
    for k, pr in enumerate(proposals):
        if k in conflicts:
            reject("competing lost names")
            continue
        if any((f, pr["tid"]) in used or (f, pr["name"]) in used_name for f in pr["frames"]):
            reject("overlapping carries")
            continue
        for f in pr["frames"]:
            used[(f, pr["tid"])] = True
            used_name[(f, pr["name"])] = True
        carries.append(pr)
    return dict(signature=signature(out), carries=carries, rejected=dict(rejected), losses=len(losses))


def apply_carries(out, lookup):
    """Timed stage: apply the offline carries to the matching v6.19 output."""
    if signature(out) != lookup["signature"]:
        raise ValueError("offline lost-name lookup does not match the v6.19 output; rebuild the offline cache")
    if not lookup["carries"]:
        return out, dict(carries=0, carried_frames=0, carried=[])
    drawn = dict(out["drawn"])
    names = dict(out["names"])
    n = 0
    log = []
    for pr in lookup["carries"]:
        value = (pr["name"], "v6_19c_lost_name")
        for f in pr["frames"]:
            drawn[(f, pr["tid"])] = value
            n += 1
        if names.get(pr["piece"]) is None and all(
                cc.label_of(drawn.get((f, pr["tid"]))) in (None, pr["name"])
                for f in out["pieces"][pr["piece"]]["frames"]):
            names[pr["piece"]] = pr["name"]
        log.append({k: v for k, v in pr.items() if k != "frames"} | {"frames": len(pr["frames"])})
    result = dict(out)
    result.update(drawn=drawn, names=names)
    return result, dict(carries=len(log), carried_frames=n, carried=log)
