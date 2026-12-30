"""Suppress short-lived unnamed duplicate boxes sitting on top of a named Tam player.

When the detector spawns a transient second Team-A box over a continuing named player, both boxes
draw and their labels collide; if the host track briefly drops out for a few frames, the transient
box takes over unnamed. This stage suppresses the duplicate on overlap frames (conf -> 0.0, matching
rules_layer) and bridges the host player's name across any brief host dropout (<= 10 frames) where
the transient box sits on the same player. Existing names are never overwritten.
"""
from collections import defaultdict

MIN_CONF = 0.30
MAX_SEG_FRAMES = 30
MIN_IOU = 0.20
MAX_BRIDGE_GAP = 10
SOURCE = "dup_box_bridge"


def _label_of(v):
    if v is None:
        return None
    if isinstance(v, (tuple, list)):
        return None if not v or v[0] is None else str(v[0])
    return str(v)


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _shown_number(t):
    rp = t.get("roster_profile") or {}
    if t.get("roster_confirmed") and rp.get("jersey_number") is not None:
        return str(rp["jersey_number"])
    return None


def suppress(T, D, team="A"):
    """Suppress transient duplicate Team-A boxes over named players. Mutates T and D in place."""
    drawn = D["drawn"] if isinstance(D, dict) and "drawn" in D else D
    by_frame = {}
    track_frames = defaultdict(list)
    track_named_count = defaultdict(int)
    held = defaultdict(dict)

    for fr in T["frames"]:
        fi = fr["win_frame"]
        active = {}
        for t in fr["tracks"]:
            if t.get("team") != team or t.get("staff") or not (t.get("conf", 1) >= MIN_CONF):
                continue
            tid = t["track_id"]
            num = _label_of(drawn.get((fi, tid))) or _shown_number(t)
            active[tid] = (t, num)
            track_frames[tid].append((fi, t, num))
            if num is not None:
                track_named_count[tid] += 1
                held[fi][num] = tid
        if active:
            by_frame[fi] = active

    # Split each track into continuous segments (gap > 15 frames starts a new segment).
    suppressed_frames = 0
    bridged_frames = 0
    segments_rep = []

    for tid, recs in track_frames.items():
        segs = []
        for r in recs:
            if segs and r[0] - segs[-1][-1][0] <= 15:
                segs[-1].append(r)
            else:
                segs.append([r])
        for seg in segs:
            if len(seg) > MAX_SEG_FRAMES:
                continue
            # Segment must be completely unnamed.
            if any(r[2] is not None for r in seg):
                continue
            # Find overlapping named hosts on each frame of seg.
            host_hits = defaultdict(list)
            for fi, t, _ in seg:
                bb = t["bbox"]
                best_h, best_ov = None, 0.0
                for htid, (ht, hnum) in by_frame.get(fi, {}).items():
                    if htid == tid or hnum is None:
                        continue
                    ov = _iou(bb, ht["bbox"])
                    if ov >= MIN_IOU and ov > best_ov:
                        best_ov = ov
                        best_h = (htid, hnum, ov)
                if best_h is not None:
                    host_hits[best_h[0]].append((fi, best_h[1], best_h[2]))
            if not host_hits:
                continue
            # Pick the dominant host.
            host_tid, hits = max(host_hits.items(), key=lambda kv: len(kv[1]))
            if len(hits) < 2 and len(hits) < 0.4 * len(seg):
                continue
            # Host must be a longer, named track and carry a single name on the overlap.
            if track_named_count[host_tid] <= len(seg):
                continue
            host_names = {h[1] for h in hits}
            if len(host_names) != 1:
                continue
            host_name = next(iter(host_names))
            overlap_fi = {h[0] for h in hits}

            # Build quick lookup of host frames near seg.
            seg_lo, seg_hi = seg[0][0] - MAX_BRIDGE_GAP, seg[-1][0] + MAX_BRIDGE_GAP
            host_near = {fi: (ht, hnum) for fi, ht, hnum in track_frames[host_tid] if seg_lo <= fi <= seg_hi}
            host_fis = sorted(host_near)

            # Verify every non-overlap frame in seg is either overlapping host or bridging a brief host dropout.
            ok = True
            bridge_list = []
            for fi, t, _ in seg:
                if fi in overlap_fi:
                    continue
                if fi in host_near:
                    # Host is present on this frame, check if still close (e.g. slight dip below MIN_IOU).
                    if _iou(t["bbox"], host_near[fi][0]["bbox"]) >= 0.10:
                        overlap_fi.add(fi)
                        continue
                    ok = False
                    break
                # Host is absent on fi: check if this is a brief dropout (<= MAX_BRIDGE_GAP) with host right here.
                prev_f = max((f for f in host_fis if f < fi), default=None)
                next_f = min((f for f in host_fis if f > fi), default=None)
                if prev_f is None or next_f is None or (next_f - prev_f) > MAX_BRIDGE_GAP:
                    ok = False
                    break
                nearest_f = prev_f if (fi - prev_f) <= (next_f - fi) else next_f
                if _iou(t["bbox"], host_near[nearest_f][0]["bbox"]) < MIN_IOU:
                    ok = False
                    break
                bridge_list.append((fi, t))
            if not ok:
                continue

            # Apply suppression on overlap frames and bridge name on host-dropout frames.
            sup_n = 0
            for fi, t, _ in seg:
                if fi in overlap_fi:
                    t["dup_box_from_conf"] = t.get("conf", 1.0)
                    t["conf"] = 0.0
                    t["dup_box_suppressed_by"] = host_tid
                    drawn.pop((fi, tid), None)
                    sup_n += 1
            br_n = 0
            for fi, t in bridge_list:
                if (fi, tid) in drawn or host_name in held[fi]:
                    continue
                drawn[(fi, tid)] = (host_name, SOURCE)
                held[fi][host_name] = tid
                br_n += 1
            suppressed_frames += sup_n
            bridged_frames += br_n
            segments_rep.append(dict(
                dup_tid=tid, host_tid=host_tid, name=host_name,
                start=seg[0][0], end=seg[-1][0],
                suppressed=sup_n, bridged=br_n,
            ))

    return dict(
        suppressed_frames=suppressed_frames,
        bridged_frames=bridged_frames,
        segments=segments_rep,
    )
