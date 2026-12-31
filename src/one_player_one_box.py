"""Final one-player-one-box resolver, run after keep_named.

Only removes a second box when the evidence is clear across the overlap:
two umpire boxes with the same umpire label that overlap and move together.
Different umpire labels stay, including two umpires who overlap.
Player pairs are left alone unless a later rule can separate duplicates from
two real players without dropping a real player.
"""
from collections import defaultdict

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
    for fr in T["frames"]:
        for t in fr["tracks"]:
            if _drawn(t):
                life[t["track_id"]] += 1
    return life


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


def resolve(T, D=None):
    life = _life(T)
    # Collect same-label umpire overlaps.
    pair_frames = defaultdict(list)
    for fr in T["frames"]:
        fi = fr["win_frame"]
        umps = [t for t in fr["tracks"] if _drawn(t) and t.get("team") == "umpire"]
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
    return dict(suppressed_frames=len(suppressed), suppressed=suppressed)
