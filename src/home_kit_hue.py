"""Restore sunlit or shadowed home-kit players that were labelled team B.

The early kit split and the brightness torso splitter can call a washed-out or shaded home shirt
team B. Brightness is not used here. Each game learns the shirt hue and chroma (Lab a*, b*) of the
two kits from the clean band samples, with team A as the home side. A team B track is restored to
team A only when the lower shirt band, which stays coloured when the upper shirt is washed out or
covered by hair, lies toward the learned home chroma and away from the learned away chroma.

Guards:
- a white shirt with pink socks is never moved to team A
- umpire and goalkeeper boxes are left alone
- tracks that already carry a name are left alone
"""
import numpy as np

MIN_CONF = 0.30
MIN_SAMPLES = 5
STEP = 5
HOME_MARGIN = 0.15
MIN_LOWER_SCORE = 0.90
MIN_LOWER_SHARE = 0.45
LOWER_SHARE_SCORE = 1.20
PINK_A_MIN = 8.0
WHITE_CHROMA_MAX = 12.0


def _visible(t):
    return t.get("conf", 1) >= MIN_CONF and not t.get("staff")


def learn_shirt_chroma(rows):
    """Median shirt (a*, b*) of team A and team B from clean band rows. Brightness is ignored."""
    rows = np.asarray(rows, float)
    if rows.ndim != 2 or rows.shape[1] < 7 or len(rows) == 0:
        return None
    ok = np.isfinite(rows[:, 5]) & np.isfinite(rows[:, 6])
    if rows.shape[1] > 3:
        ok &= rows[:, 3] == 0
    out = {}
    for team, flag in (("A", 0), ("B", 1)):
        m = ok & (rows[:, 2] == flag)
        if m.sum() < 20:
            return None
        out[team] = np.median(rows[m][:, 5:7], axis=0)
    axis = out["A"] - out["B"]
    if float(np.hypot(axis[0], axis[1])) < 3.0:
        return None
    out["axis"] = axis
    return out


def home_score(chroma, model):
    """0 at the away chroma, 1 at the home chroma, using hue/chroma only."""
    axis = model["axis"]
    den = float(np.dot(axis, axis))
    if den < 1e-6:
        return 0.0
    return float(np.dot(np.asarray(chroma, float) - model["B"], axis) / den)


def white_shirt_pink_socks(shirt_chroma, sock_ab):
    if shirt_chroma is None or sock_ab is None:
        return False
    chroma = float(np.hypot(shirt_chroma[0], shirt_chroma[1]))
    return chroma <= WHITE_CHROMA_MAX and float(sock_ab[0]) >= PINK_A_MIN


def should_restore(team, role, lower_shirt_ab, upper_shirt_ab, sock_ab, model, named=False, lower_share=None):
    """Whether one team B track should become team A.

    The lower shirt must sit clearly toward the learned home chroma, and that
    has to hold on enough sampled frames. A weak lean toward home is not enough:
    white opposition shirts and staff jackets can lean slightly that way.
    """
    if team != "B" or named or model is None:
        return False
    if role in ("umpire", "gk", "other", "staff"):
        return False
    if lower_shirt_ab is None:
        return False
    if white_shirt_pink_socks(upper_shirt_ab, sock_ab):
        return False
    score = home_score(lower_shirt_ab, model)
    if score < MIN_LOWER_SCORE:
        return False
    if lower_share is not None and lower_share < MIN_LOWER_SHARE:
        return False
    return True


def _band_ab(img, bb, lo, hi):
    import cv2
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bb]
    bh, bw = max(1, y2 - y1), max(1, x2 - x1)
    ya, yb = max(0, y1 + int(lo * bh)), min(h, y1 + int(hi * bh))
    xa, xb = max(0, x1 + int(0.28 * bw)), min(w, x1 + int(0.72 * bw))
    crop = img[ya:yb, xa:xb]
    if crop.size < 20:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    return np.array([float(np.median(lab[:, 1]) - 128.0), float(np.median(lab[:, 2]) - 128.0)])


def sample_tracks(video, tracks_by_tid):
    """Sample lower shirt, upper shirt and socks for selected tracks, every STEP observations."""
    import cv2
    need = {}
    for tid, obs in tracks_by_tid.items():
        for fi, bb in obs[::STEP]:
            need.setdefault(fi, []).append((tid, bb))
    got = {tid: {"low": [], "up": [], "sock": []} for tid in tracks_by_tid}
    if not need:
        return got
    cap = cv2.VideoCapture(str(video))
    fi = 0
    last = max(need)
    while fi <= last:
        ok, img = cap.read()
        if not ok:
            break
        for tid, bb in need.get(fi, []):
            low = _band_ab(img, bb, 0.34, 0.55)
            up = _band_ab(img, bb, 0.18, 0.36)
            sock = _band_ab(img, bb, 0.78, 0.95)
            if low is not None:
                got[tid]["low"].append(low)
            if up is not None:
                got[tid]["up"].append(up)
            if sock is not None:
                got[tid]["sock"].append(sock)
        fi += 1
    cap.release()
    return got


def _median(samples):
    if len(samples) < MIN_SAMPLES:
        return None
    return np.median(np.asarray(samples, float), axis=0)


def restore_home_kit(T, video, bands_path):
    """Relabel team B tracks whose lower-shirt hue/chroma matches the learned home kit."""
    rows = np.load(bands_path)["rows"]
    model = learn_shirt_chroma(rows)
    if model is None or not video:
        return []
    by = {}
    roles = {}
    named = {}
    for fr in T["frames"]:
        fi = fr["win_frame"]
        for t in fr["tracks"]:
            tid = t["track_id"]
            team = t.get("team")
            roles.setdefault(tid, set()).add(team)
            if t.get("roster_confirmed") or t.get("confirmed_jersey") or t.get("name"):
                named[tid] = True
            if team == "B" and _visible(t):
                by.setdefault(tid, []).append((fi, t["bbox"]))
    chosen = {}
    for tid, obs in by.items():
        role_set = roles.get(tid, set())
        if role_set & {"umpire", "gk", "other"}:
            continue
        if len(obs) < MIN_SAMPLES * STEP:
            continue
        chosen[tid] = obs
    samples = sample_tracks(video, chosen)
    changed = []
    restore_ids = set()
    for tid, obs in chosen.items():
        low = _median(samples[tid]["low"])
        up = _median(samples[tid]["up"])
        sock = _median(samples[tid]["sock"])
        lows = samples[tid]["low"]
        share = None
        if lows:
            share = float(np.mean([home_score(v, model) >= LOWER_SHARE_SCORE for v in lows]))
        if should_restore("B", "B", low, up, sock, model, named=named.get(tid, False), lower_share=share):
            restore_ids.add(tid)
    if not restore_ids:
        return []
    counts = {tid: 0 for tid in restore_ids}
    spans = {tid: [None, None] for tid in restore_ids}
    for fr in T["frames"]:
        fi = fr["win_frame"]
        for t in fr["tracks"]:
            tid = t["track_id"]
            if tid in restore_ids and t.get("team") == "B":
                t["kit_hue_from"] = "B"
                t["team"] = "A"
                counts[tid] += 1
                spans[tid][0] = fi if spans[tid][0] is None else spans[tid][0]
                spans[tid][1] = fi
    for tid in sorted(restore_ids):
        changed.append(dict(tid=int(tid), boxes=int(counts[tid]), start=spans[tid][0], end=spans[tid][1]))
    return changed

