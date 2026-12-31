"""Rejoin team-split track pieces and decide team once from whole-group kit evidence.

The second-pass track cleaner splits a continuous track into alternating A/B IDs
when single-frame kit labels flip, saving the pre-split ID in profile_track_id.
Here we group consecutive unnamed pieces of the same profile_track_id across
short, spatially continuous gaps, then decide whether the rejoined group is
away (team B) from the game's learned kit colours over all clean samples in the
group. Only the team label changes; track IDs are untouched.

Guards:
- Any segment containing a confirmed Tam name is a hard boundary and is never
  included in a group or bridged across.
- Confirmed Tam frames are never modified.
- Umpires, goalkeepers and staff boxes are left alone.
"""
from collections import defaultdict
import math
import numpy as np

import away_sock_team as ast

GAP_FRAMES = 15
DIST_MAX = 0.30
MIN_GROUP_SAMPLES = 8
MIN_AWAY_VOTE_SHARE = 0.50
MIN_RESTART_SAMPLES = 3
RESTART_GAP_FRAMES = 5
MIN_PREV_B_FRAMES = 5


def _drawn_named(val):
    return isinstance(val, tuple) and bool(val) and val[0] not in (None, "", "A", "B")


def _is_named(t, drawn, fi):
    if t.get("roster_profile") is not None or t.get("name") or t.get("roster_confirmed"):
        return True
    return _drawn_named(drawn.get((fi, t["track_id"])))


def _foot_dist_norm(ta, tb):
    ba = ta["bbox"]
    bb = tb["bbox"]
    ax = 0.5 * (ba[0] + ba[2])
    ay = float(ba[3])
    ah = max(1.0, float(ba[3] - ba[1]))
    bx = 0.5 * (bb[0] + bb[2])
    by = float(bb[3])
    bh = max(1.0, float(bb[3] - bb[1]))
    return math.hypot(bx - ax, by - ay) / (0.5 * (ah + bh))


def _scan_segments(T, drawn, gap_frames=GAP_FRAMES):
    """Single pass over T['frames'] returning per-(pid, tid) segments and per-tid segments."""
    segs = []
    by_prof = defaultdict(list)
    active = {}  # tid -> [items, last_fi, last_tm, named, pid]
    drawn_get = drawn.get if drawn else None
    named_tids = {k[1] for k, v in drawn.items() if isinstance(v, tuple) and v and v[0] not in (None, "", "A", "B")} if drawn else set()
    frames = T["frames"]
    # Ensure frame order if frames are not already sorted
    if len(frames) > 1 and any(frames[i]["win_frame"] > frames[i + 1]["win_frame"] for i in range(len(frames) - 1)):
        frames = sorted(frames, key=lambda fr: fr["win_frame"])

    for fr in frames:
        fi = int(fr["win_frame"])
        for t in fr["tracks"]:
            tm = t.get("team")
            if tm != "A" and tm != "B":
                continue
            if t.get("staff"):
                continue
            tid = t["track_id"]
            st = active.get(tid)
            if st is None:
                pid = t.get("profile_track_id", tid)
                nm = (tm == "A") and bool(t.get("roster_confirmed") or t.get("roster_profile") is not None or t.get("name"))
                if tm == "A" and not nm and tid in named_tids:
                    v = drawn_get((fi, tid))
                    nm = isinstance(v, tuple) and bool(v) and v[0] not in (None, "", "A", "B")
                active[tid] = [[(fi, t)], fi, tm, nm, pid]
            elif fi - st[1] > gap_frames or tm != st[2]:
                seg = (tid, st[0], st[3])
                segs.append(seg)
                by_prof[st[4]].append(seg)
                nm = (tm == "A") and bool(t.get("roster_confirmed") or t.get("roster_profile") is not None or t.get("name"))
                if tm == "A" and not nm and tid in named_tids:
                    v = drawn_get((fi, tid))
                    nm = isinstance(v, tuple) and bool(v) and v[0] not in (None, "", "A", "B")
                st[0] = [(fi, t)]
                st[1] = fi
                st[2] = tm
                st[3] = nm
            else:
                st[0].append((fi, t))
                st[1] = fi
                if tm == "A" and not st[3]:
                    if t.get("roster_confirmed") or t.get("roster_profile") is not None or t.get("name"):
                        st[3] = True
                    elif tid in named_tids:
                        v = drawn_get((fi, tid))
                        if isinstance(v, tuple) and v and v[0] not in (None, "", "A", "B"):
                            st[3] = True

    for tid, st in active.items():
        seg = (tid, st[0], st[3])
        segs.append(seg)
        by_prof[st[4]].append(seg)
    return segs, by_prof


def build_groups(T, drawn, gap_frames=GAP_FRAMES, dist_max=DIST_MAX, by_prof=None):
    """Group consecutive unnamed A/B segments sharing profile_track_id."""
    if by_prof is None:
        _, by_prof = _scan_segments(T, drawn, gap_frames=gap_frames)

    groups = []
    for pid, segs in by_prof.items():
        if len(segs) < 2:
            continue
        segs.sort(key=lambda s: s[1][0][0])
        cur = []
        for tid, items, named in segs:
            if named:
                if len(cur) >= 2:
                    groups.append((pid, cur))
                cur = []
                continue
            if not cur:
                cur = [(tid, items)]
                continue
            _ptid, pitems = cur[-1]
            gap = items[0][0] - pitems[-1][0]
            if 1 <= gap <= gap_frames and _foot_dist_norm(pitems[-1][1], items[0][1]) <= dist_max:
                cur.append((tid, items))
            else:
                if len(cur) >= 2:
                    groups.append((pid, cur))
                cur = [(tid, items)]
        if len(cur) >= 2:
            groups.append((pid, cur))

    mixed = []
    for pid, ch in groups:
        has_a = False
        has_b = False
        for _tid, items in ch:
            for _fi, t in items:
                tm = t.get("team")
                if tm == "A":
                    has_a = True
                elif tm == "B":
                    has_b = True
                if has_a and has_b:
                    break
            if has_a and has_b:
                break
        if has_a and has_b:
            mixed.append((pid, ch))
    return mixed


def group_is_away(arr, kit):
    """Decide whether a rejoined group's clean band rows are clearly away (team B)."""
    if kit is None or not ast.away_socks_are_distinct(kit):
        return False
    if arr is None or len(arr) < MIN_GROUP_SAMPLES or arr.shape[1] < 13:
        return False
    med_shirt_a = float(np.median(arr[:, 5]))
    med_mid = np.median(arr[:, 7:10], axis=0)
    med_sock_a = float(np.median(arr[:, 11]))

    home_sock_a = float(kit["A"]["sock"][0])
    away_sock_a = float(kit["B"]["sock"][0])
    sock_thr = home_sock_a + ast.SOCK_A_FRACTION * (away_sock_a - home_sock_a)

    if ast.shirt_is_home_blue(med_shirt_a, kit):
        return False
    if ast.lower_shirt_is_home(med_mid, kit):
        return False
    if med_sock_a < sock_thr:
        return False

    home_shirt = float(kit["A"]["shirt_a"])
    away_shirt = float(kit["B"]["shirt_a"])
    shirt_home = np.abs(arr[:, 5] - home_shirt) < np.abs(arr[:, 5] - away_shirt)
    mid_ok = np.isfinite(arr[:, 7:10]).all(axis=1)
    mid_home = mid_ok & (arr[:, 9] <= ast.LOWER_HOME_B) & (arr[:, 8] >= ast.LOWER_HOME_A)
    home_votes = int((shirt_home | mid_home).sum())
    away_votes = int(((~shirt_home) & (~mid_home) & (arr[:, 11] >= sock_thr)).sum())
    if away_votes / len(arr) < MIN_AWAY_VOTE_SHARE:
        return False
    return away_votes > home_votes


def _rows_by_tid(arr, needed_tids):
    """Slice clean band rows by track ID using vectorized numpy (last row per frame wins)."""
    if not needed_tids or arr.ndim != 2 or len(arr) == 0 or arr.shape[1] < 13:
        return {}
    tids = arr[:, 1].astype(np.int64)
    sub = arr[np.isin(tids, np.fromiter(needed_tids, dtype=np.int64))]
    if len(sub) == 0:
        return {}
    mask = np.isfinite(sub[:, 4:7]).all(axis=1) & np.isfinite(sub[:, 10:13]).all(axis=1)
    if sub.shape[1] > 3:
        mask &= sub[:, 3] != 1
    sub = sub[mask]
    if len(sub) == 0:
        return {}
    sub_tid = sub[:, 1].astype(np.int64)
    order = np.argsort(sub_tid, kind="stable")
    sub = sub[order]
    sub_tid = sub_tid[order]
    uniq, starts = np.unique(sub_tid, return_index=True)
    ends = np.append(starts[1:], len(sub))
    out = {}
    for t_val, s, e in zip(uniq.tolist(), starts.tolist(), ends.tolist()):
        chunk = sub[s:e]
        frames = chunk[:, 0].astype(np.int64)
        # Keep last row per frame if duplicates exist
        if len(frames) > 1:
            idx_map = {}
            for k, fv in enumerate(frames.tolist()):
                idx_map[fv] = k
            if len(idx_map) < len(frames):
                keep_idx = list(idx_map.values())
                chunk = chunk[keep_idx]
                frames = chunk[:, 0].astype(np.int64)
        out[t_val] = (frames, chunk)
    return out


def _select_frames(rows_map, tid, frame_list):
    entry = rows_map.get(tid)
    if entry is None:
        return None
    frames, chunk = entry
    if len(frame_list) == len(frames) and frames[0] == frame_list[0] and frames[-1] == frame_list[-1]:
        return chunk
    fset = np.fromiter(frame_list, dtype=np.int64)
    m = np.isin(frames, fset)
    return chunk[m] if m.any() else None



def _median_kit(rows, kit):
    """Return home, away or unknown for a set of clean kit samples."""
    if rows is None or len(rows) == 0 or kit is None:
        return None
    r = np.asarray(rows, float)
    shirt = float(np.median(r[:, 5]))
    sock = np.median(r[:, 11:13], axis=0)
    mids = r[np.isfinite(r[:, 7:10]).all(axis=1), 7:10]
    mid = np.median(mids, axis=0) if len(mids) else None
    shirt_home = ast.shirt_is_home_blue(shirt, kit)
    lower_home = ast.lower_shirt_is_home(mid, kit)
    sock_home = ast.socks_are_home(sock, kit)
    # Shadowed away socks can be dark blue-ish, but their red chroma still
    # separates them from the learned home socks.
    threshold = float(kit["A"]["sock"][0]) + ast.SOCK_A_FRACTION * (
        float(kit["B"]["sock"][0]) - float(kit["A"]["sock"][0]))
    sock_away = float(sock[0]) >= threshold
    if shirt_home or lower_home or (sock_home and not sock_away):
        return "home"
    if sock_away:
        return "away"
    return None


def _continuous(prev, nxt, dist_max=DIST_MAX):
    return (1 <= nxt[0][0] - prev[-1][0] <= GAP_FRAMES
            and _foot_dist_norm(prev[-1][1], nxt[0][1]) <= dist_max)


def _local_protected_ids(ch, rows_map, kit, model=None):
    """Preserve home-kit runs when a shared profile switches between players."""
    flat = [(tid, fi, t) for tid, items in ch for fi, t in items]
    protected = set()

    lookup = {}
    # Build lookup only once per track.
    seen_tracks = set()
    for tid, _ in ch:
        if tid in seen_tracks:
            continue
        seen_tracks.add(tid)
        entry = rows_map.get(tid)
        if entry is not None:
            for fr, row in zip(entry[0].tolist(), entry[1]):
                lookup[tid, fr] = row

    i = 0
    while i < len(flat):
        if flat[i][2].get("team") != "A":
            i += 1
            continue
        j = i + 1
        while j < len(flat) and flat[j][2].get("team") == "A":
            j += 1
        run = flat[i:j]
        own = [lookup[tid, fi] for tid, fi, _ in run if (tid, fi) in lookup]
        evidence = _median_kit(own, kit)
        home = evidence == "home"
        if evidence is None:
            # If the run itself is inconclusive, retain it as A only when the
            # nearest readable neighbouring run is home and neither side is away.
            neighbours = []
            for step, k in ((-1, i - 1), (1, j)):
                near = []
                while 0 <= k < len(flat) and len(near) < MIN_RESTART_SAMPLES:
                    if abs(flat[k][1] - (run[0][1] if step < 0 else run[-1][1])) > GAP_FRAMES:
                        break
                    tid, fi, t = flat[k]
                    if (tid, fi) in lookup:
                        near.append(lookup[tid, fi])
                    k += step
                nk = _median_kit(near, kit)
                if nk is not None:
                    neighbours.append(nk)
            home = bool(neighbours) and all(n == "home" for n in neighbours)
        if home:
            protected.update(id(t) for _, _, t in run)
        i = j
    return protected


def apply_restart_rule(T, D, arr, kit, away_seed=None, segs=None, by_prof=None, gap_frames=RESTART_GAP_FRAMES, dist_max=DIST_MAX):
    """Keep a new unnamed track on team B when it starts where a settled team-B track
    just ended and its kit matches the per-game away seed/learned away kit or is unreadable."""
    distinct_socks = kit is not None and ast.away_socks_are_distinct(kit)
    if away_seed is None and not distinct_socks:
        return dict(restarts=0, boxes=0, tracks=[])
    import home_kit_hue as hkh
    drawn = D.get("drawn", {}) if isinstance(D, dict) else {}
    if segs is None or by_prof is None:
        segs, by_prof = _scan_segments(T, drawn, gap_frames=GAP_FRAMES)

    b_by_frame = defaultdict(list)
    a_starts = []
    for tid, items, named in segs:
        if items[-1][1].get("team") == "B":
            if sum(1 for _, t in items if t.get("team") == "B") >= MIN_PREV_B_FRAMES:
                b_by_frame[items[-1][0]].append((tid, items))
        if not named and items[0][1].get("team") == "A":
            a_starts.append((tid, items))
    if not b_by_frame or not a_starts:
        return dict(restarts=0, boxes=0, tracks=[])

    candidates = []
    predecessors = {}
    for tid, items in a_starts:
        f0, t0 = items[0]
        matches = []
        for prev_f in range(f0 - gap_frames, f0):
            for btid, prev_items in b_by_frame.get(prev_f, ()):
                bt = prev_items[-1][1]
                if btid != tid and _foot_dist_norm(bt, t0) <= dist_max:
                    matches.append((btid, prev_items))
        if matches:
            candidates.append((tid, items))
            predecessors[tid, f0] = matches

    if not candidates:
        return dict(restarts=0, boxes=0, tracks=[])

    hmodel = hkh.learn_shirt_chroma(arr) if (away_seed is not None and not distinct_socks) else None
    profile_pos = {}
    for pid, ps in by_prof.items():
        ps.sort(key=lambda z: z[1][0][0])
        for i, (stid, sits, _) in enumerate(ps):
            profile_pos[stid, sits[0][0]] = (pid, i)

    def context(key):
        # Nearby continuous pieces of the same profile, on both sides.
        pid, i = profile_pos[key]
        ps = by_prof[pid]
        base_items = ps[i][1]
        result = []
        for step in (-1, 1):
            cur = i
            while 0 <= cur + step < len(ps):
                nxt = cur + step
                left, right = (nxt, cur) if step < 0 else (cur, nxt)
                if ps[nxt][2] or not _continuous(ps[left][1], ps[right][1]):
                    break
                other = ps[nxt][1]
                if other[0][0] > base_items[-1][0] + 30 or other[-1][0] < base_items[0][0] - 30:
                    break
                result.append((ps[nxt][0], [
                    (fi, t) for fi, t in other
                    if base_items[0][0] - 30 <= fi <= base_items[-1][0] + 30
                ]))
                cur = nxt
        return result

    contexts = {}
    needed = {tid for tid, _ in candidates}
    for tid, items in candidates:
        key = (tid, items[0][0])
        ctx = list(predecessors[key]) + context(key)
        for ptid, pitems in predecessors[key]:
            pkey = (ptid, pitems[0][0])
            # Extend only backwards through the predecessor's continuous profile.
            for ctid, citems in context(pkey):
                if citems[-1][0] < items[0][0]:
                    ctx.append((ctid, citems))
        contexts[key] = ctx
        needed.update(ctid for ctid, _ in ctx)
    rows_map = _rows_by_tid(arr, needed)

    def collect(parts):
        arrays = []
        seen = set()
        for ctid, citems in parts:
            frames = []
            for fi, _ in citems:
                if (fi, ctid) not in seen:
                    seen.add((fi, ctid))
                    frames.append(fi)
            sub = _select_frames(rows_map, ctid, frames) if frames else None
            if sub is not None and len(sub):
                arrays.append(sub)
        return np.vstack(arrays) if arrays else None
    restarts = 0
    boxes = 0
    tracks = set()
    for tid, items in candidates:
        sub = _select_frames(rows_map, tid, [fi for fi, _ in items])
        if sub is None or len(sub) == 0:
            # Never blindly flip a track with zero kit samples (e.g. a Tam player
            # separating out of an occluded B box).
            continue
        med_sh_ab = np.median(sub[:, 5:7], axis=0)
        med_mid = np.median(sub[:, 7:10], axis=0)
        med_sk_ab = np.median(sub[:, 11:13], axis=0)
        if kit is not None and distinct_socks:
            own = _median_kit(sub, kit)
            if own != "away":
                continue
            key = (tid, items[0][0])
            prev = _median_kit(collect(predecessors[key]), kit)
            ctx = _median_kit(collect(contexts[key]), kit)
            # Do not inherit a B label from a mislabelled home-kit predecessor.
            if prev == "home" or (prev is None and ctx == "home"):
                continue
            keep_b = True
        elif away_seed is not None:
            if kit is not None and (
                ast.shirt_is_home_blue(float(med_sh_ab[0]), kit)
                or ast.lower_shirt_is_home(med_mid, kit)
                or ast.socks_are_home(med_sk_ab, kit)
            ):
                keep_b = False
            else:
                keep_b = hkh.matches_away_seed(med_sh_ab, med_sk_ab, away_seed=away_seed, model=hmodel)
        else:
            keep_b = False
        if not keep_b:
            continue
        moved = 0
        for fi, t in items:
            if t.get("team") == "A" and not _is_named(t, drawn, fi):
                t["team"] = "B"
                t["team_restart_from"] = "A"
                moved += 1
        if moved:
            restarts += 1
            boxes += moved
            tracks.add(int(tid))
    return dict(restarts=restarts, boxes=boxes, tracks=sorted(tracks))


def apply(T, D, rows, away_seed=None, kit=None):
    """Rejoin split unnamed track pieces and apply the team-B restart rule."""
    arr = np.asarray(rows, dtype=float)
    if kit is None:
        kit = ast.learn_kit_colours(arr)
    distinct_socks = kit is not None and ast.away_socks_are_distinct(kit)
    if not distinct_socks and away_seed is None:
        return dict(applied=False, groups=0, boxes=0, tracks=[], restart=dict(restarts=0, boxes=0, tracks=[]))

    drawn = D.get("drawn", {}) if isinstance(D, dict) else {}
    segs, by_prof = _scan_segments(T, drawn, gap_frames=GAP_FRAMES)

    home_model = None
    changed_groups = 0
    changed_boxes = 0
    changed_tracks = set()
    rejoin_applied = False

    if distinct_socks:
        rejoin_applied = True
        mixed = build_groups(T, drawn, by_prof=by_prof)
        if mixed:
            needed_tids = {tid for _pid, ch in mixed for tid, _items in ch}
            rows_map = _rows_by_tid(arr, needed_tids)
            for _pid, ch in mixed:
                parts = []
                for tid, items in ch:
                    sub = _select_frames(rows_map, tid, [fi for fi, _ in items])
                    if sub is not None and len(sub):
                        parts.append(sub)
                if not parts:
                    continue
                clean = parts[0] if len(parts) == 1 else np.vstack(parts)
                if not group_is_away(clean, kit):
                    continue
                protected = _local_protected_ids(ch, rows_map, kit, home_model)
                group_moved = 0
                for tid, items in ch:
                    for fi, t in items:
                        if id(t) in protected:
                            continue
                        if t.get("team") == "A" and not _is_named(t, drawn, fi):
                            t["team"] = "B"
                            t["team_rejoin_from"] = "A"
                            group_moved += 1
                            changed_tracks.add(int(tid))
                if group_moved:
                    changed_groups += 1
                    changed_boxes += group_moved

    restart_rep = apply_restart_rule(T, D, arr, kit, away_seed=away_seed, segs=segs, by_prof=by_prof)
    return dict(
        applied=rejoin_applied or restart_rep["restarts"] > 0,
        groups=changed_groups,
        boxes=changed_boxes,
        tracks=sorted(changed_tracks),
        restart=restart_rep,
    )
