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
                got[tid]["low"].append((fi, low))
            if up is not None:
                got[tid]["up"].append(up)
            if sock is not None:
                got[tid]["sock"].append(sock)
        fi += 1
    cap.release()
    return got


def _median(samples):
    vals = [v for v in samples]
    if vals and isinstance(vals[0], tuple):
        vals = [v for _, v in vals]
    if len(vals) < MIN_SAMPLES:
        return None
    return np.median(np.asarray(vals, float), axis=0)


CLEAR_OPPOSITION_SCORE = 0.0
GAP_FRAMES = 15


def _segments(samples):
    """Split sampled frames into contiguous segments at a time gap."""
    segs = []
    cur = []
    prev = None
    for item in samples:
        fi = int(item[0])
        if prev is not None and fi - prev > GAP_FRAMES:
            if cur:
                segs.append(cur)
            cur = []
        cur.append(item)
        prev = fi
    if cur:
        segs.append(cur)
    return segs


def _segment_is_home(seg, model):
    if len(seg) < 2:
        return False
    scores = [home_score(ab, model) for _, ab in seg]
    share = float(np.mean([sc >= LOWER_SHARE_SCORE for sc in scores]))
    return float(np.median(scores)) >= MIN_LOWER_SCORE and share >= MIN_LOWER_SHARE


def home_stretches(samples, model):
    """Home-kit stretches within a track.

    A time gap starts a new segment. Inside a segment, weak or ambiguous samples
    stay inside a home stretch. A clear opposition sample (score at or below
    CLEAR_OPPOSITION_SCORE) breaks the stretch. A piece is kept only when its
    own median and clear-home share meet the track rule.

    The returned span is extended through the frames between the kept samples
    and the neighbouring clear opposition sample, without crossing that sample
    and without crossing a time gap.
    """
    kept = []
    for seg in _segments(samples):
        scored = [(int(fi), home_score(ab, model)) for fi, ab in seg]
        pieces = []
        cur = []
        for fi, score in scored:
            if score <= CLEAR_OPPOSITION_SCORE:
                if cur:
                    pieces.append(cur)
                    cur = []
            else:
                cur.append((fi, score))
        if cur:
            pieces.append(cur)
        for piece in pieces:
            scores = [sc for _, sc in piece]
            if len(piece) < 2:
                continue
            share = float(np.mean([sc >= LOWER_SHARE_SCORE for sc in scores]))
            if float(np.median(scores)) < MIN_LOWER_SCORE or share < MIN_LOWER_SHARE:
                continue
            start, end = piece[0][0], piece[-1][0]
            # Extend toward the neighbouring sample, stopping at clear opposition.
            idx = {fi: i for i, (fi, _) in enumerate(scored)}
            i0, i1 = idx[start], idx[end]
            if i0 > 0:
                prev_fi, prev_sc = scored[i0 - 1]
                if prev_sc <= CLEAR_OPPOSITION_SCORE:
                    start = prev_fi + 1
                else:
                    start = prev_fi
            if i1 + 1 < len(scored):
                next_fi, next_sc = scored[i1 + 1]
                if next_sc <= CLEAR_OPPOSITION_SCORE:
                    end = next_fi - 1
                else:
                    end = next_fi
            else:
                end = int(seg[-1][0])
            if i0 == 0:
                start = int(seg[0][0])
            kept.append((start, end))
    return kept


def frame_in_stretches(fi, stretches, samples):
    """True when fi is inside a kept stretch, including frames between its samples."""
    for a, b in stretches:
        if a <= fi <= b:
            return True
    return False


def extend_stretches(stretches, samples, present):
    """Extend a kept stretch to the edge of its contiguous segment only.

    Frames between the stretch bounds are already included. A stretch that
    already reaches the first or last sample of its segment is extended to the
    first or last contiguous track frame of that segment. It is not expanded
    across a clear opposition break inside the segment.
    """
    if not stretches or not present:
        return stretches
    present = sorted(int(f) for f in present)
    groups = []
    cur = [present[0]]
    for fi in present[1:]:
        if fi - cur[-1] > 1:
            groups.append(cur)
            cur = [fi]
        else:
            cur.append(fi)
    groups.append(cur)
    sample_frames = [int(fi) for fi, _ in samples]
    out = []
    for a, b in stretches:
        na, nb = a, b
        for g in groups:
            if not (g[0] <= a and b <= g[-1]):
                continue
            seg_samples = [fi for fi in sample_frames if g[0] <= fi <= g[-1]]
            if seg_samples and a <= seg_samples[0]:
                na = g[0]
            if seg_samples and b >= seg_samples[-1]:
                nb = g[-1]
            break
        out.append((na, nb))
    return out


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
            share = float(np.mean([home_score(v, model) >= LOWER_SHARE_SCORE for _, v in lows]))
        if should_restore("B", "B", low, up, sock, model, named=named.get(tid, False), lower_share=share):
            restore_ids.add(tid)
    if not restore_ids:
        return []
    stretches = {}
    for tid in restore_ids:
        kept = home_stretches(samples[tid]["low"], model)
        present = [fi for fi, _bb in obs]
        stretches[tid] = extend_stretches(kept, samples[tid]["low"], present)
    counts = {tid: 0 for tid in restore_ids}
    spans = {tid: [None, None] for tid in restore_ids}
    for fr in T["frames"]:
        fi = fr["win_frame"]
        for t in fr["tracks"]:
            tid = t["track_id"]
            if tid in restore_ids and t.get("team") == "B" and frame_in_stretches(fi, stretches[tid], samples[tid]["low"]):
                t["kit_hue_from"] = "B"
                t["team"] = "A"
                counts[tid] += 1
                spans[tid][0] = fi if spans[tid][0] is None else spans[tid][0]
                spans[tid][1] = fi
    for tid in sorted(restore_ids):
        changed.append(dict(tid=int(tid), boxes=int(counts[tid]), start=spans[tid][0], end=spans[tid][1]))
    return changed



def read_restored_jerseys(T, video, restored):
    """Read jerseys on boxes restored to team A. The offline OCR skipped team B boxes."""
    ids = {int(r["tid"]) for r in restored or []}
    if not ids or not video:
        return {}
    import cv2
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR(use_angle_cls=False)
    need = {}
    for fr in T["frames"]:
        fi = fr["win_frame"]
        for t in fr["tracks"]:
            if t["track_id"] in ids and t.get("team") == "A" and t.get("kit_hue_from") == "B" and _visible(t):
                x1, y1, x2, y2 = t["bbox"]
                if (y2 - y1) < 60:
                    continue
                need.setdefault(fi, []).append((t["track_id"], t["bbox"]))
    out = {}
    if not need:
        return out
    cap = cv2.VideoCapture(str(video))
    fi = 0
    last = max(need)
    while fi <= last:
        ok, img = cap.read()
        if not ok:
            break
        for tid, bb in need.get(fi, []):
            x1, y1, x2, y2 = bb
            h, w = y2 - y1, x2 - x1
            a = max(0, int(y1))
            b = min(img.shape[0], int(y1 + 0.62 * h))
            c = max(0, int(x1 - 0.15 * w))
            d = min(img.shape[1], int(x2 + 0.15 * w))
            crop = img[a:b, c:d]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            res, _ = ocr(crop, use_det=True, use_cls=False, use_rec=True)
            reads = []
            for item in res or []:
                text = str(item[1]).strip()
                conf = float(item[2])
                digits = "".join(ch for ch in text if ch.isdigit())
                if digits and conf >= 0.55:
                    reads.append((int(fi), digits, conf))
            if reads:
                out.setdefault(int(tid), []).extend(reads)
        fi += 1
    cap.release()
    for tid in out:
        out[tid].sort()
    return out
