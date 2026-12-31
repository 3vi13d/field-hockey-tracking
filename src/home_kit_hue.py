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
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SEEK_GAP = 90
DECODE_WORKERS = 4
OCR_WORKERS = 9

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


GAP_FRAMES = 15
RESTART_DIST_MAX = 0.30


def away_seed_from_fixture(fixture, team_model=None):
    """Extract per-game opposition shirt/sock Lab chroma from the fixture seed."""
    if not fixture:
        return None
    import team_kit_seed as tks
    rep = tks.seed_and_confirm(fixture, team_model)
    if not rep.get("seeded"):
        return None
    opp = rep.get("opposition_seed") or {}
    tam = rep.get("tam_seed") or {}
    opp_shirt = tks._lab(opp.get("shirt"))
    opp_socks = tks._lab(opp.get("socks"))
    tam_shirt = tks._lab(tam.get("shirt"))
    if opp_shirt is None and opp_socks is None:
        return None
    return dict(
        shirt_ab=None if opp_shirt is None else np.asarray(opp_shirt[1:3], float),
        sock_ab=None if opp_socks is None else np.asarray(opp_socks[1:3], float),
        home_shirt_ab=None if tam_shirt is None else np.asarray(tam_shirt[1:3], float),
    )


def white_shirt_pink_socks(shirt_chroma, sock_ab):
    """Guard against moving an away-kit or unreadable track to team A. Fails closed."""
    if shirt_chroma is None or sock_ab is None:
        return True
    chroma = float(np.hypot(shirt_chroma[0], shirt_chroma[1]))
    return chroma <= WHITE_CHROMA_MAX and float(sock_ab[0]) >= PINK_A_MIN


def matches_away_seed(shirt_chroma, sock_ab, away_seed=None, model=None):
    """True when the kit matches the per-game seeded away kit or is unreadable (fails closed)."""
    if shirt_chroma is None or sock_ab is None:
        return True
    if not away_seed:
        return white_shirt_pink_socks(shirt_chroma, sock_ab)
    sh = np.asarray(shirt_chroma, float)
    sk = np.asarray(sock_ab, float)
    if model is not None and home_score(sh, model) >= 0.5:
        return False
    seed_sh = away_seed.get("shirt_ab")
    seed_sk = away_seed.get("sock_ab")
    home_sh = away_seed.get("home_shirt_ab")
    shirt_match = True
    if seed_sh is not None:
        seed_chroma = float(np.hypot(seed_sh[0], seed_sh[1]))
        if seed_chroma <= WHITE_CHROMA_MAX:
            shirt_match = float(np.hypot(sh[0], sh[1])) <= WHITE_CHROMA_MAX
        elif home_sh is not None:
            shirt_match = float(np.linalg.norm(sh - seed_sh)) <= float(np.linalg.norm(sh - home_sh))
        else:
            shirt_match = float(np.linalg.norm(sh - seed_sh)) <= WHITE_CHROMA_MAX
    sock_match = True
    if seed_sk is not None:
        norm = float(np.hypot(seed_sk[0], seed_sk[1]))
        if norm > 1e-6:
            # Require positive alignment with seeded away sock chroma and not strongly opposite on b*
            proj = float(np.dot(sk, seed_sk) / norm)
            cos_sim = proj / max(1e-6, float(np.hypot(sk[0], sk[1])))
            sock_match = proj >= PINK_A_MIN and cos_sim >= 0.5
    return bool(shirt_match and sock_match)


def _foot_dist_norm(bb_a, bb_b):
    ax = 0.5 * (bb_a[0] + bb_a[2])
    ay = float(bb_a[3])
    ah = max(1.0, float(bb_a[3] - bb_a[1]))
    bx = 0.5 * (bb_b[0] + bb_b[2])
    by = float(bb_b[3])
    bh = max(1.0, float(bb_b[3] - bb_b[1]))
    return float(np.hypot(bx - ax, by - ay) / (0.5 * (ah + bh)))


def restarted_from_team_b(tid, obs, team_b_ends, gap_frames=GAP_FRAMES, dist_max=RESTART_DIST_MAX):
    """True when tid starts right where another team-B track just ended."""
    if not obs or not team_b_ends:
        return False
    f0, bb0 = obs[0]
    for other_tid, f_end, bb_end in team_b_ends:
        if other_tid == tid:
            continue
        gap = f0 - f_end
        if 1 <= gap <= gap_frames and _foot_dist_norm(bb_end, bb0) <= dist_max:
            return True
    return False


def should_restore(team, role, lower_shirt_ab, upper_shirt_ab, sock_ab, model, named=False, lower_share=None,
                   away_seed=None, restarted_from_b=False):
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
    if matches_away_seed(upper_shirt_ab, sock_ab, away_seed=away_seed, model=model):
        return False
    if restarted_from_b and matches_away_seed(lower_shirt_ab, sock_ab, away_seed=away_seed, model=model):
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


def _jersey_crop(img, bb):
    x1, y1, x2, y2 = bb
    h, w = y2 - y1, x2 - x1
    a = max(0, int(y1))
    b = min(img.shape[0], int(y1 + 0.62 * h))
    c = max(0, int(x1 - 0.15 * w))
    d = min(img.shape[1], int(x2 + 0.15 * w))
    return img[a:b, c:d]


def _decode(video, need, process):
    """Visit requested frames in order, splitting contiguous ranges across readers."""
    import cv2
    frames = sorted(need)
    if not frames:
        return []
    n = min(len(frames), DECODE_WORKERS * 3) if len(frames) >= 200 else 1
    parts = [frames[i * len(frames) // n:(i + 1) * len(frames) // n] for i in range(n)]

    def run(part):
        cap = cv2.VideoCapture(str(video))
        local = []
        failed = None
        try:
            pos = None
            for fi in part:
                if pos is None:
                    if fi and not cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi)):
                        failed = fi
                        break
                    pos = fi
                elif fi - pos >= SEEK_GAP:
                    if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi)):
                        failed = fi
                        break
                    pos = fi
                ok = True
                while pos < fi:
                    if not cap.grab():
                        ok = False
                        break
                    pos += 1
                if not ok:
                    failed = fi
                    break
                ok, img = cap.read()
                if not ok:
                    failed = fi
                    break
                pos = fi + 1
                local.append((fi, process(fi, img)))
        finally:
            cap.release()
        return local, failed

    if n == 1:
        results = [run(parts[0])]
    else:
        with ThreadPoolExecutor(min(DECODE_WORKERS, n)) as ex:
            results = list(ex.map(run, parts))
    failures = [failed for _, failed in results if failed is not None]
    stop = min(failures) if failures else None
    return [(fi, value) for local, _ in results for fi, value in local if stop is None or fi < stop]


def sample_tracks(video, tracks_by_tid, model=None, jersey_cache=None):
    """Sample lower shirt, upper shirt and socks for selected tracks, every STEP observations."""
    need = {}
    for tid, obs in tracks_by_tid.items():
        for j, (fi, bb) in enumerate(obs):
            sampled = j % STEP == 0
            jersey = jersey_cache is not None and (bb[3] - bb[1]) >= 60
            if sampled or jersey:
                need.setdefault(fi, []).append((tid, bb, sampled, jersey))
    got = {tid: {"low": [], "up": [], "sock": []} for tid in tracks_by_tid}
    if not need:
        return got

    # Only discard work once the lower-shirt rule can no longer restore a track.
    prune = model is not None
    totals = {tid: len(obs[::STEP]) for tid, obs in tracks_by_tid.items()}
    counts = {tid: [0, 0, 0, 0] for tid in tracks_by_tid}
    dead = set()
    lock = threading.Lock()
    crops = {}

    def process(fi, img):
        values = []
        for tid, bb, sampled, jersey in need[fi]:
            if sampled:
                low = _band_ab(img, bb, 0.34, 0.55)
                reject = False
                if prune:
                    with lock:
                        c = counts[tid]
                        c[0] += 1
                        if low is not None:
                            sc = home_score(low, model)
                            c[1] += int(sc < LOWER_SHARE_SCORE)
                            c[2] += int(sc < MIN_LOWER_SCORE)
                            c[3] += 1
                        valid = c[3]
                        remaining = totals[tid] - c[0]
                        good = valid - c[1] + remaining
                        possible = good + c[1]
                        if possible and good / possible < MIN_LOWER_SHARE:
                            reject = True
                        if c[2] > (valid + remaining) / 2:
                            reject = True
                        if reject:
                            dead.add(tid)
                            crops.pop(tid, None)
                values.append((tid, low, _band_ab(img, bb, 0.18, 0.36), _band_ab(img, bb, 0.78, 0.95)))
            if jersey and tid not in dead:
                crop = _jersey_crop(img, bb)
                if crop.size:
                    copied = crop.copy()
                    with lock:
                        if tid not in dead:
                            crops.setdefault(tid, {}).setdefault(fi, []).append((tuple(bb), copied))
        return values

    decoded = _decode(video, need, process)
    for fi, values in decoded:
        for tid, low, up, sock in values:
            if low is not None:
                got[tid]["low"].append((fi, low))
            if up is not None:
                got[tid]["up"].append(up)
            if sock is not None:
                got[tid]["sock"].append(sock)
    if jersey_cache is not None:
        if len(decoded) < len(need):
            available = {fi for fi, _ in decoded}
            crops = {tid: {fi: e for fi, e in by_frame.items() if fi in available}
                     for tid, by_frame in crops.items()}
        for tid, by_frame in crops.items():
            for fi, entries in by_frame.items():
                jersey_cache[(fi, tid)] = entries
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
    """Extend smoothing across short B gaps on the same contiguous segment.

    A kept home stretch is extended to the first and last frame of its
    contiguous presence segment. A time gap still separates segments, so an
    opposition stretch on the other side of a gap stays team B. Short edge
    gaps and short gaps between home stretches inside one segment are filled.
    """
    if not stretches or not present:
        return stretches
    present = sorted(int(f) for f in present)
    groups = []
    cur = [present[0]]
    for fi in present[1:]:
        if fi - cur[-1] > GAP_FRAMES:
            groups.append(cur)
            cur = [fi]
        else:
            cur.append(fi)
    groups.append(cur)
    out = []
    used = set()
    for g in groups:
        if any(g[0] <= a and b <= g[-1] or (a <= g[-1] and b >= g[0]) for a, b in stretches):
            # Only extend when the kept stretch overlaps this contiguous segment.
            if any(not (b < g[0] or a > g[-1]) for a, b in stretches):
                span = (g[0], g[-1])
                if span not in used:
                    out.append(span)
                    used.add(span)
    return out


def restore_home_kit(T, video, bands_path, jersey_cache=None, stored=None, capture=None, away_seed=None):
    """Relabel team B tracks whose lower-shirt hue/chroma matches the learned home kit."""
    if stored is not None:
        model = stored.data["colour_model"]
    else:
        with np.load(bands_path) as bands_file:
            rows = bands_file["rows"]
        model = learn_shirt_chroma(rows)
    if model is None or not video:
        if stored is not None:
            from home_kit_cache import fail
            fail("cannot restore: no colour model or source video")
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
        if named.get(tid, False):
            continue
        chosen[tid] = obs
    if stored is not None:
        stored.check_tracks(chosen)
        samples = stored.data["colour_samples"]
    else:
        samples = sample_tracks(video, chosen, model=model, jersey_cache=jersey_cache)
        if capture is not None:
            capture["colour_samples"] = samples
            capture["chosen"] = chosen
    changed = []
    if stored is not None:
        stretches = stored.data["restore_plan"]
        restore_ids = set(stretches)
    else:
        team_b_ends = [(tid, obs[-1][0], obs[-1][1]) for tid, obs in by.items() if obs]
        restore_ids = set()
        for tid, obs in chosen.items():
            low = _median(samples[tid]["low"])
            up = _median(samples[tid]["up"])
            sock = _median(samples[tid]["sock"])
            lows = samples[tid]["low"]
            share = None
            if lows:
                share = float(np.mean([home_score(v, model) >= LOWER_SHARE_SCORE for _, v in lows]))
            restarted = restarted_from_team_b(tid, obs, team_b_ends)
            if should_restore("B", "B", low, up, sock, model, named=named.get(tid, False), lower_share=share,
                              away_seed=away_seed, restarted_from_b=restarted):
                restore_ids.add(tid)
        if jersey_cache is not None:
            for key in [k for k in jersey_cache if k[1] not in restore_ids]:
                del jersey_cache[key]
        stretches = {}
        for tid in restore_ids:
            kept = home_stretches(samples[tid]["low"], model)
            present = [fi for fi, _bb in chosen[tid]]
            stretches[tid] = extend_stretches(kept, samples[tid]["low"], present)
        if capture is not None:
            capture["restore_plan"] = stretches
            capture["colour_model"] = model
    if not restore_ids:
        return []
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



def read_restored_jerseys(T, video, restored, jersey_cache=None):
    """Read jerseys on boxes restored to team A. The offline OCR skipped team B boxes."""
    ids = {int(r["tid"]) for r in restored or []}
    if not ids or not video:
        return {}
    import cv2
    from rapidocr_onnxruntime import RapidOCR

    cache = jersey_cache or {}
    jobs = []
    missing = {}
    used = {}
    for fr in T["frames"]:
        fi = fr["win_frame"]
        for t in fr["tracks"]:
            tid = t["track_id"]
            if tid in ids and t.get("team") == "A" and t.get("kit_hue_from") == "B" and _visible(t):
                bb = t["bbox"]
                if (bb[3] - bb[1]) < 60:
                    continue
                index = len(jobs)
                jobs.append([fi, tid, None])
                key = (fi, tid)
                k = used.get(key, 0)
                used[key] = k + 1
                entries = cache.get(key, [])
                if k < len(entries) and entries[k][0] == tuple(bb):
                    jobs[index][2] = entries[k][1]
                else:
                    missing.setdefault(fi, []).append((index, bb))

    if missing:
        def extract(fi, img):
            for index, bb in missing[fi]:
                crop = _jersey_crop(img, bb)
                if crop.size:
                    jobs[index][2] = crop.copy()
        _decode(video, missing, extract)

    jobs = [job for job in jobs if job[2] is not None]
    out = {}
    if not jobs:
        return out

    workers = min(OCR_WORKERS, len(jobs))
    local = threading.local()

    def recognize(job):
        fi, tid, crop = job
        ocr = getattr(local, "ocr", None)
        if ocr is None:
            if workers == 1:
                ocr = RapidOCR(use_angle_cls=False)
            else:
                ocr = RapidOCR(use_angle_cls=False, intra_op_num_threads=2, inter_op_num_threads=1)
            local.ocr = ocr
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        res, _ = ocr(crop, use_det=True, use_cls=False, use_rec=True)
        reads = []
        for item in res or []:
            text = str(item[1]).strip()
            conf = float(item[2])
            digits = "".join(ch for ch in text if ch.isdigit())
            if digits and conf >= 0.55:
                reads.append((int(fi), digits, conf))
        return reads

    if workers == 1:
        results = [recognize(jobs[0])]
    else:
        with ThreadPoolExecutor(workers) as ex:
            results = list(ex.map(recognize, jobs))
    for (fi, tid, _), reads in zip(jobs, results):
        if reads:
            out.setdefault(int(tid), []).extend(reads)
    for tid in out:
        out[tid].sort()
    if jersey_cache is not None:
        jersey_cache.clear()
    return out
