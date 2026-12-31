"""Final one-player-one-box resolver, run after keep_named.

Only removes a second box when the evidence is clear across the overlap:
two umpire boxes with the same umpire label that overlap and move together.
Different umpire labels stay, including two umpires who overlap.
Player pairs are left alone unless a later rule can separate duplicates from
two real players without dropping a real player.
"""
from collections import defaultdict

import numpy as np

MIN_CONF = 0.30
MIN_IOM = 0.20
MAX_OFFSET_SPAN = 0.45


def _drawn(t):
    return t.get("conf", 1.0) >= MIN_CONF and not t.get("staff")


def _iom(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    bb = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / min(aa, bb)


def _centre(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0, max(1.0, b[3] - b[1]))


def _life(T):
    life = defaultdict(int)
    umpires = []
    for fr in T["frames"]:
        umps = []
        for t in fr["tracks"]:
            if t.get("conf", 1.0) >= MIN_CONF and not t.get("staff"):
                life[t["track_id"]] += 1
                if t.get("team") == "umpire":
                    umps.append(t)
        if len(umps) > 1:
            umpires.append((fr["win_frame"], umps))
    return life, umpires


def _survivor(a, b, life):
    """Keep the detected, longer-established box."""
    def key(t):
        return (
            0 if t.get("interpolated") else 1,
            life[t["track_id"]],
            float(t.get("conf", 1.0)),
        )
    return (a, b) if key(a) >= key(b) else (b, a)


def _offset_span(samples):
    if len(samples) < 2:
        return 0.0
    xs = [s[0] for s in samples]
    ys = [s[1] for s in samples]
    return ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2) ** 0.5


def resolve(T, D=None, bands=None, hair=None):
    life, umpires = _life(T)
    # Collect same-label umpire overlaps.
    pair_frames = defaultdict(list)
    for fi, umps in umpires:
        for i in range(len(umps)):
            for j in range(i + 1, len(umps)):
                a, b = umps[i], umps[j]
                la, lb = a.get("umpire_label"), b.get("umpire_label")
                if not la or la != lb:
                    continue
                if _iom(a["bbox"], b["bbox"]) < MIN_IOM:
                    continue
                key = tuple(sorted((a["track_id"], b["track_id"])))
                ca, cb = _centre(a["bbox"]), _centre(b["bbox"])
                scale = (ca[2] + cb[2]) / 2.0
                pair_frames[key].append((fi, (ca[0] - cb[0]) / scale, (ca[1] - cb[1]) / scale))

    suppressed = []
    for key, rows in pair_frames.items():
        if _offset_span([(r[1], r[2]) for r in rows]) > MAX_OFFSET_SPAN:
            continue
        frames = {r[0] for r in rows}
        for fr in T["frames"]:
            if fr["win_frame"] not in frames:
                continue
            by = {t["track_id"]: t for t in fr["tracks"]}
            a, b = by.get(key[0]), by.get(key[1])
            if not a or not b or not _drawn(a) or not _drawn(b):
                continue
            keep, drop = _survivor(a, b, life)
            drop["conf"] = 0.0
            drop["dup_box_suppressed_by"] = keep["track_id"]
            drop["one_player_one_box"] = "same_umpire_label"
            suppressed.append(dict(frame=fr["win_frame"], dropped=drop["track_id"], kept=keep["track_id"]))
    _resolve_players(T, life, bands, hair, suppressed)
    return dict(suppressed_frames=len(suppressed), suppressed=suppressed)


def _index_rows(rows, tracks=None):
    idx = {}
    if rows is None:
        return idx
    if isinstance(rows, np.ndarray):
        if tracks is not None and len(rows):
            rows = rows[np.isin(rows[:, 1].astype(np.int64), list(tracks))]
        rows = rows.tolist()
    for r in rows:
        tid = int(r[1])
        if tracks is not None and tid not in tracks:
            continue
        idx[(int(r[0]), tid)] = r
    return idx


class _Appearance:
    """Look up and cache appearance signatures only for the tracks needed."""

    def __init__(self, rows, tracks):
        self.cache = {}
        self.rows = None
        self.source = rows
        if isinstance(rows, np.ndarray) and rows.ndim == 2 and len(rows):
            frames = rows[:, 0]
            if np.all(frames[1:] >= frames[:-1]) and np.all(frames == frames.astype(np.int64)):
                self.frames = frames
                return
        self.rows = _index_rows(rows, tracks)

    def row(self, fi, tid):
        if self.rows is not None:
            return self.rows.get((fi, tid))
        left = int(np.searchsorted(self.frames, fi, side="left"))
        right = int(np.searchsorted(self.frames, fi, side="right"))
        for i in range(right - 1, left - 1, -1):
            r = self.source[i]
            if int(r[1]) == tid:
                return r
        return None

    def signature(self, fi, tid, sl):
        key = (fi, tid, sl.start, sl.stop)
        if key not in self.cache:
            r = self.row(fi, tid)
            v = None if r is None else [float(x) for x in r[sl]]
            if v is not None and any(x != x for x in v):
                v = None
            self.cache[key] = v
        return self.cache[key]


def _dist(idx, fi, a, b, sl):
    va, vb = idx.signature(fi, a, sl), idx.signature(fi, b, sl)
    if va is None or vb is None:
        return None
    return sum((x - y) ** 2 for x, y in zip(va, vb)) ** 0.5


def _number(t):
    if not t.get("roster_confirmed"):
        return None
    rp = t.get("roster_profile") or {}
    n = rp.get("jersey_number")
    return None if n is None else str(n)


def _median(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    return vals[len(vals) // 2]


def _appearance_matches(bands, hair, frames, a, b):
    shirts, socks, hairs = [], [], []
    for fi in frames:
        shirts.append(_dist(bands, fi, a, b, slice(4, 10)))
        socks.append(_dist(bands, fi, a, b, slice(10, 13)))
        hairs.append(_dist(hair, fi, a, b, slice(2, 8)))
    shirt, sock, hr = _median(shirts), _median(socks), _median(hairs)
    if shirt is None or sock is None:
        return False
    if shirt > 35 or sock > 40:
        return False
    if hr is not None and hr > 30:
        return False
    return True


def _windows(fis):
    fis = sorted(fis)
    wins, start = [], 0
    for i in range(1, len(fis) + 1):
        if i == len(fis) or fis[i] - fis[i - 1] > 3:
            wins.append(fis[start:i])
            start = i
    return wins


def _resolve_players(T, life, bands, hair, suppressed):
    if bands is None or len(bands) == 0:
        return
    first = {}
    pair = defaultdict(list)
    by_frame = {}
    for fr in T["frames"]:
        fi = fr["win_frame"]
        team_a, team_b = [], []
        for i, t in enumerate(fr["tracks"]):
            if t.get("conf", 1.0) >= MIN_CONF and not t.get("staff"):
                tid = t["track_id"]
                if tid not in first:
                    first[tid] = fi
                team = t.get("team")
                if team == "A":
                    team_a.append((t["bbox"][0], i, t))
                elif team == "B":
                    team_b.append((t["bbox"][0], i, t))
        found = []
        for group in (team_a, team_b):
            n = len(group)
            if n < 2:
                continue
            group.sort(key=lambda e: e[0])
            for k in range(n - 1):
                _, i, a = group[k]
                ab = a["bbox"]
                a_end = ab[2]
                for m in range(k + 1, n):
                    b_start, j, b = group[m]
                    if b_start >= a_end:
                        break
                    bb = b["bbox"]
                    if bb[1] >= ab[3] or ab[1] >= bb[3]:
                        continue
                    if _iom(ab, bb) < 0.20:
                        continue
                    found.append((i, j) if i < j else (j, i))
        if found:
            found.sort()
            tracks = fr["tracks"]
            for i, j in found:
                x, y = tracks[i]["track_id"], tracks[j]["track_id"]
                pair[(x, y) if x <= y else (y, x)].append(fi)
            by_frame[fi] = {t["track_id"]: t for t in tracks}

    long_tracks = set()
    for (a, b), fis in pair.items():
        if len(fis) >= 8:
            long_tracks.add(a)
            long_tracks.add(b)
    source_bands, source_hair = bands, hair
    bands = hair = None

    qualified = set()
    qualified_offset = {}
    for (a, b), fis in pair.items():
        for w in _windows(fis):
            if len(w) < 8:
                continue
            birth_a, birth_b = first.get(a), first.get(b)
            new_a = birth_a is not None and birth_b is not None and birth_a >= w[0] - 2 and birth_b < w[0] - 5
            new_b = birth_a is not None and birth_b is not None and birth_b >= w[0] - 2 and birth_a < w[0] - 5
            if not (new_a or new_b):
                continue
            ba = np.asarray([by_frame[fi][a]["bbox"] for fi in w], dtype=float)
            bb = np.asarray([by_frame[fi][b]["bbox"] for fi in w], dtype=float)
            ha = np.maximum(1.0, ba[:, 3] - ba[:, 1])
            hb = np.maximum(1.0, bb[:, 3] - bb[:, 1])
            scale = (ha + hb) / 2.0
            ox = ((ba[:, 0] + ba[:, 2]) / 2.0 - (bb[:, 0] + bb[:, 2]) / 2.0) / scale
            oy = ((ba[:, 1] + ba[:, 3]) / 2.0 - (bb[:, 1] + bb[:, 3]) / 2.0) / scale
            sx = float(ox.max() - ox.min())
            sy = float(oy.max() - oy.min())
            if (sx ** 2 + sy ** 2) ** 0.5 > 0.20:
                continue
            if bands is None:
                bands = _Appearance(source_bands, long_tracks)
                hair = _Appearance(source_hair, long_tracks)
            if not _appearance_matches(bands, hair, w, a, b):
                continue
            offs = list(zip(ox.tolist(), oy.tolist()))
            named_split = 0
            for fi in w:
                na, nb = _number(by_frame[fi][a]), _number(by_frame[fi][b])
                if (na is None) != (nb is None):
                    named_split += 1
            if named_split < max(1, int(0.6 * len(w))):
                continue
            qualified.add((a, b))
            qualified_offset[(a, b)] = (
                sorted(o[0] for o in offs)[len(offs) // 2],
                sorted(o[1] for o in offs)[len(offs) // 2],
            )

    for a, b in qualified:
        for fi in pair[(a, b)]:
            ta, tb = by_frame[fi].get(a), by_frame[fi].get(b)
            if not ta or not tb or not _drawn(ta) or not _drawn(tb):
                continue
            na, nb = _number(ta), _number(tb)
            if (na is None) == (nb is None):
                continue
            keep, drop = (ta, tb) if na is not None else (tb, ta)
            # Only continue while this overlap still looks like the same player.
            ca, cb = _centre(ta["bbox"]), _centre(tb["bbox"])
            scale = (ca[2] + cb[2]) / 2.0
            off = ((ca[0] - cb[0]) / scale, (ca[1] - cb[1]) / scale)
            ref = qualified_offset.get((a, b))
            if ref is None:
                continue
            if ((off[0] - ref[0]) ** 2 + (off[1] - ref[1]) ** 2) ** 0.5 > 0.25:
                continue
            drop["conf"] = 0.0
            drop["dup_box_suppressed_by"] = keep["track_id"]
            drop["one_player_one_box"] = "new_track_same_player"
            suppressed.append(dict(frame=fi, dropped=drop["track_id"], kept=keep["track_id"]))
