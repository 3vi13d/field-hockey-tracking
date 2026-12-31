"""Suppress short-lived unnamed duplicate boxes sitting on top of a named team A player.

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
    x0 = a[0] if a[0] > b[0] else b[0]
    y0 = a[1] if a[1] > b[1] else b[1]
    x1 = a[2] if a[2] < b[2] else b[2]
    y1 = a[3] if a[3] < b[3] else b[3]
    w = x1 - x0
    if w <= 0.0:
        return 0.0
    h = y1 - y0
    if h <= 0.0:
        return 0.0
    inter = w * h
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0.0 else 0.0


def _shown_number(t):
    if not t.get("roster_confirmed"):
        return None
    rp = t.get("roster_profile")
    if rp and rp.get("jersey_number") is not None:
        return str(rp["jersey_number"])
    return None



LONGER_MAX_SEG_FRAMES = 150


def _suppress_longer_takeovers(T, drawn, team, shared=None):
    """Remove longer unnamed overlaps when a new named track takes over an existing box.

    Only hide a box while the named host is visible in the same frame. Requiring the host
    to begin on the existing box avoids treating two independent players at a set piece
    as duplicates.
    """
    if shared and shared.get("team") == team:
        track_fis, track_ts, frame_map = shared["track_fis"], shared["track_ts"], shared["frame_map"]
    else:
        track_fis, track_ts, frame_map = defaultdict(list), defaultdict(list), {}
        for fr in T["frames"]:
            fi = fr["win_frame"]
            frame_map[fi] = fr["tracks"]
            for t in fr["tracks"]:
                if t.get("team") == team and not t.get("staff") and t.get("conf", 1.0) >= MIN_CONF:
                    track_fis[t["track_id"]].append(fi)
                    track_ts[t["track_id"]].append(t)

    def visible(t):
        return t.get("team") == team and not t.get("staff") and t.get("conf", 1.0) >= MIN_CONF

    def name(fi, t):
        return _label_of(drawn.get((fi, t["track_id"]))) or _shown_number(t)

    host_maps = {}

    def host_map(htid):
        if htid not in host_maps:
            host_maps[htid] = dict(zip(track_fis[htid], track_ts[htid]))
        return host_maps[htid]

    reports = []
    total = 0
    for tid, fis in track_fis.items():
        start = 0
        while start < len(fis):
            end = start + 1
            while end < len(fis) and fis[end] - fis[end - 1] <= 15:
                end += 1
            seg_f = fis[start:end]
            seg_t = track_ts[tid][start:end]
            start = end
            if not MAX_SEG_FRAMES < len(seg_f) <= LONGER_MAX_SEG_FRAMES:
                continue
            if any(name(fi, t) is not None for fi, t in zip(seg_f, seg_t)):
                continue

            first_seen = {}
            candidates = []
            for k, (fi, t) in enumerate(zip(seg_f, seg_t)):
                for h in frame_map.get(fi, ()):
                    htid = h["track_id"]
                    if htid == tid or htid in first_seen or not visible(h):
                        continue
                    first_seen[htid] = fi
                    if k < 3 or name(fi, h) is None:
                        continue
                    H = host_map(htid)
                    if any(f in H for f in range(fi - 16, fi)):
                        continue
                    if _iou(t["bbox"], h["bbox"]) >= MIN_IOU:
                        candidates.append(htid)

            qualifying = []
            for htid in candidates:
                H = host_map(htid)
                co = [(fi, t, H[fi]) for fi, t in zip(seg_f, seg_t) if fi in H]
                if len(co) < 6 or len(track_fis[htid]) <= len(seg_f):
                    continue
                names = {name(fi, h) for fi, t, h in co} - {None}
                if len(names) != 1:
                    continue
                overlapping = aligned = 0
                strong = 0
                for fi, t, h in co:
                    a, b = t["bbox"], h["bbox"]
                    ov = _iou(a, b)
                    overlapping += ov >= 0.10
                    strong += ov >= MIN_IOU
                    ha, hb = a[3] - a[1], b[3] - b[1]
                    aligned += (abs(a[3] - b[3]) <= 0.12 * max(ha, hb)
                                and min(ha, hb) >= 0.70 * max(ha, hb))
                if (overlapping >= 0.85 * len(co) and strong >= 3
                        and aligned >= 0.75 * len(co)):
                    qualifying.append((htid, next(iter(names))))

            # Ambiguous matches to more than one named player keep the original box.
            if len(qualifying) != 1:
                continue
            htid, host_name = qualifying[0]
            H = host_map(htid)
            changed = []
            tail = 0
            for fi, t in zip(seg_f, seg_t):
                h = H.get(fi)
                if h is None or not visible(h) or name(fi, h) != host_name or not visible(t):
                    continue
                a, b = t["bbox"], h["bbox"]
                ha, hb = a[3] - a[1], b[3] - b[1]
                ov = _iou(a, b)
                same_line = (abs(a[3] - b[3]) <= 0.20 * max(ha, hb)
                             and min(ha, hb) >= 0.60 * max(ha, hb))
                if ov < 0.10 and not (ov > 0.0 and same_line):
                    continue
                if not same_line and ov < MIN_IOU:
                    continue
                t["dup_box_from_conf"] = t.get("conf", 1.0)
                t["conf"] = 0.0
                t["dup_box_suppressed_by"] = htid
                drawn.pop((fi, tid), None)
                changed.append(fi)
            if changed:
                total += len(changed)
                reports.append(dict(dup_tid=tid, host_tid=htid, name=host_name,
                                    start=changed[0], end=changed[-1], suppressed=len(changed),
                                    bridged=0, reason="named track took over existing unnamed box"))
    return total, reports




def _suppress_short(T, D, team="A", shared=None):
    """Suppress transient duplicate Team-A boxes over named players. Mutates T and D in place."""
    drawn = D["drawn"] if isinstance(D, dict) and "drawn" in D else D
    drawn_get = drawn.get
    frames = T["frames"]

    # Pass 1: collect active Team-A frame indices & box dicts in parallel lists (no tuple allocs).
    if shared and shared.get("team") == team:
        # The rescue pass already indexed these final tracks and does not change the boxes.
        track_fis, track_ts, frame_map = shared["track_fis"], shared["track_ts"], shared["frame_map"]
    else:
        track_fis = defaultdict(list)
        track_ts = defaultdict(list)
        frame_map = {}
        for fr in frames:
            fi = fr["win_frame"]
            ts = fr["tracks"]
            frame_map[fi] = ts
            for t in ts:
                if t.get("team") == team and not t.get("staff") and t.get("conf", 1.0) >= MIN_CONF:
                    tid = t["track_id"]
                    track_fis[tid].append(fi)
                    track_ts[tid].append(t)

    # Identify short unnamed candidate segments (index slices into track_fis/track_ts).
    cand_segs = []
    needed_frames = set()
    for tid, fis in track_fis.items():
        n = len(fis)
        ts = track_ts[tid]
        i = 0
        while i < n:
            j = i + 1
            while j < n and fis[j] - fis[j - 1] <= 15:
                j += 1
            if j - i <= MAX_SEG_FRAMES:
                unnamed = True
                for k in range(i, j):
                    if _label_of(drawn_get((fis[k], tid))) is not None or _shown_number(ts[k]) is not None:
                        unnamed = False
                        break
                if unnamed:
                    cand_segs.append((tid, fis[i:j], ts[i:j]))
                    needed_frames.update(fis[i:j])
            i = j

    if not cand_segs:
        return dict(suppressed_frames=0, bridged_frames=0, segments=[])

    # Pass 2: index active named Team-A boxes ONLY on needed_frames.
    by_frame = {}
    held = defaultdict(dict)
    for fi in needed_frames:
        ts = frame_map.get(fi)
        if not ts:
            continue
        active = []
        h_fi = held[fi]
        for t in ts:
            if t.get("team") != team or t.get("staff") or t.get("conf", 1.0) < MIN_CONF:
                continue
            htid = t["track_id"]
            num = _label_of(drawn_get((fi, htid))) or _shown_number(t)
            if num is not None:
                active.append((htid, t, num))
                h_fi[num] = htid
        if active:
            by_frame[fi] = active

    named_count_cache = {}

    def named_count(htid):
        c = named_count_cache.get(htid)
        if c is None:
            c = 0
            for fi, t in zip(track_fis[htid], track_ts[htid]):
                if _label_of(drawn_get((fi, htid))) is not None or _shown_number(t) is not None:
                    c += 1
            named_count_cache[htid] = c
        return c

    suppressed_frames = 0
    bridged_frames = 0
    segments_rep = []

    for tid, seg_fis, seg_ts in cand_segs:
        seg_len = len(seg_fis)
        host_hits = defaultdict(list)
        for fi, t in zip(seg_fis, seg_ts):
            active = by_frame.get(fi)
            if not active:
                continue
            bb = t["bbox"]
            best_h = None
            best_ov = 0.0
            for htid, ht, hnum in active:
                if htid == tid:
                    continue
                ov = _iou(bb, ht["bbox"])
                if ov >= MIN_IOU and ov > best_ov:
                    best_ov = ov
                    best_h = (htid, hnum, ov)
            if best_h is not None:
                host_hits[best_h[0]].append((fi, best_h[1], best_h[2]))
        if not host_hits:
            continue
        host_tid, hits = max(host_hits.items(), key=lambda kv: len(kv[1]))
        if len(hits) < 2 and len(hits) < 0.4 * seg_len:
            continue
        if named_count(host_tid) <= seg_len:
            continue
        host_names = {h[1] for h in hits}
        if len(host_names) != 1:
            continue
        host_name = next(iter(host_names))
        overlap_fi = {h[0] for h in hits}

        seg_lo, seg_hi = seg_fis[0] - MAX_BRIDGE_GAP, seg_fis[-1] + MAX_BRIDGE_GAP
        host_near = {fi: ht for fi, ht in zip(track_fis[host_tid], track_ts[host_tid]) if seg_lo <= fi <= seg_hi}
        host_fis = sorted(host_near)

        ok = True
        bridge_list = []
        for fi, t in zip(seg_fis, seg_ts):
            if fi in overlap_fi:
                continue
            if fi in host_near:
                if _iou(t["bbox"], host_near[fi]["bbox"]) >= 0.10:
                    overlap_fi.add(fi)
                    continue
                ok = False
                break
            prev_f = max((f for f in host_fis if f < fi), default=None)
            next_f = min((f for f in host_fis if f > fi), default=None)
            if prev_f is None or next_f is None or (next_f - prev_f) > MAX_BRIDGE_GAP:
                ok = False
                break
            nearest_f = prev_f if (fi - prev_f) <= (next_f - fi) else next_f
            if _iou(t["bbox"], host_near[nearest_f]["bbox"]) < MIN_IOU:
                ok = False
                break
            bridge_list.append((fi, t))
        if not ok:
            continue

        sup_n = 0
        for fi, t in zip(seg_fis, seg_ts):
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
            start=seg_fis[0], end=seg_fis[-1],
            suppressed=sup_n, bridged=br_n,
        ))

    return dict(
        suppressed_frames=suppressed_frames,
        bridged_frames=bridged_frames,
        segments=segments_rep,
    )


def suppress(T, D, team="A", shared=None):
    """Run the existing short-duplicate pass, then handle longer unnamed overlaps."""
    report = _suppress_short(T, D, team=team, shared=shared)
    drawn = D["drawn"] if isinstance(D, dict) and "drawn" in D else D
    count, segments = _suppress_longer_takeovers(T, drawn, team, shared)
    report["suppressed_frames"] += count
    report["segments"].extend(segments)
    return report
