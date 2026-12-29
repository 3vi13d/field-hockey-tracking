"""v6.19 crossing geometry and appearance / jersey-read corrections.

Pure functions over in-memory data. No track, frame or game is special-cased.
"""
import bisect
import math
from collections import Counter, defaultdict

import numpy as np

PARTS = ("shoe", "sock", "hair")
MERGE_GAP = 10          # frames: merge interruptions inside one overlap event
WINDOW = 30             # frames before and after an event (about 1 s)
STEP = 3                # sample every third frame
MIN_SAMPLES = 3
CONF_MIN = 0.30

# Strong jersey reads use the same confidence as the existing clean reads.
READ_CONF = 0.80
# Three reads spread over at least half a second, two thirds of the local reads.
READ_MIN = 3
READ_SPAN = 15
READ_SHARE = 2.0 / 3.0


def label_of(v):
    if v is None:
        return None
    return str(v[0] if isinstance(v, (tuple, list)) else v)


def overlap(a, b):
    """True when two boxes overlap enough for one player to occlude the other."""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return False
    inter = ix * iy
    aa = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    bb = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = aa + bb - inter
    small = min(aa, bb)
    return (union > 0 and inter / union >= 0.10) or (small > 0 and inter / small >= 0.20)


def _nearby_cross(a, b):
    """Distance between box centres, normalised by the mean height."""
    h = ((a[3] - a[1]) + (b[3] - b[1])) / 2.0
    if h <= 0:
        return False
    dx = ((a[0] + a[2]) - (b[0] + b[2])) / 2.0
    dy = ((a[1] + a[3]) - (b[1] + b[3])) / 2.0
    return math.hypot(dx, dy) < 0.5 * h


class Geometry:
    """Index of player boxes and same-team crossing events."""

    def __init__(self, frames):
        self.boxes = {}
        self.tracks = defaultdict(dict)
        pair_frames = defaultdict(list)
        self.occluded = set()
        prev_order = {}
        for fr in frames:
            fi = fr["win_frame"]
            teams = defaultdict(list)
            for t in fr["tracks"]:
                tid = t["track_id"]
                self.boxes[(fi, tid)] = t
                self.tracks[tid][fi] = t
                # Occlusion lowers detector confidence, so low-confidence boxes still define crossings.
                if t.get("team") in ("A", "B") and not t.get("staff"):
                    teams[t["team"]].append(t)
            for team in sorted(teams):
                ts = sorted(teams[team], key=lambda t: t["track_id"])
                n = len(ts)
                if n < 2:
                    continue
                bb = np.asarray([t["bbox"] for t in ts], dtype=float)
                ix = np.minimum(bb[:, None, 2], bb[None, :, 2]) - np.maximum(bb[:, None, 0], bb[None, :, 0])
                iy = np.minimum(bb[:, None, 3], bb[None, :, 3]) - np.maximum(bb[:, None, 1], bb[None, :, 1])
                cx = (bb[:, 0] + bb[:, 2]) / 2.0
                cy = (bb[:, 1] + bb[:, 3]) / 2.0
                ht = bb[:, 3] - bb[:, 1]
                mh = (ht[:, None] + ht[None, :]) / 2.0
                close = np.hypot(cx[:, None] - cx[None, :], cy[:, None] - cy[None, :]) < 0.5 * mh
                cand = np.triu(((ix > 0) & (iy > 0)) | close, 1)
                for i, j in zip(*np.nonzero(cand)):
                    a, b = ts[int(i)], ts[int(j)]
                    key = (a["track_id"], b["track_id"])
                    hit = overlap(a["bbox"], b["bbox"])
                    if _nearby_cross(a["bbox"], b["bbox"]):
                        # A crossing without much overlap still reverses left-right order.
                        order = 1 if cx[i] >= cx[j] else -1
                        old = prev_order.get(key)
                        if old is not None and fi - old[0] <= MERGE_GAP and old[1] != order:
                            hit = True
                        prev_order[key] = (fi, order)
                    if hit:
                        pair_frames[key].append(fi)
        self.events = []
        for (a, b), fs in sorted(pair_frames.items()):
            start = last = fs[0]
            for f in fs[1:]:
                if f - last > MERGE_GAP:
                    self.events.append(dict(a=a, b=b, start=start, end=last))
                    start = f
                last = f
            self.events.append(dict(a=a, b=b, start=start, end=last))
        self.events.sort(key=lambda e: (e["start"], e["end"], e["a"], e["b"]))
        self.by_track = defaultdict(list)
        for k, e in enumerate(self.events):
            e["id"] = k
            self.by_track[e["a"]].append(e)
            self.by_track[e["b"]].append(e)
            for f in range(e["start"], e["end"] + 1):
                self.occluded.add((f, e["a"]))
                self.occluded.add((f, e["b"]))

    def crossings_between(self, tid, lo, hi):
        """Events of a track that intersect the inclusive frame interval."""
        return [e for e in self.by_track.get(tid, ()) if e["start"] <= hi and e["end"] >= lo]

    def usable(self, fi, tid):
        t = self.boxes.get((fi, tid))
        return (t is not None and not t.get("staff") and t.get("conf", 1) >= CONF_MIN
                and not t.get("interpolated"))


def median_vec(rows):
    """Component-wise median ignoring NaN; all-missing components stay NaN."""
    a = np.asarray(rows, dtype=float)
    if a.size == 0:
        return np.full((3, 3), np.nan)
    a = a.reshape(-1, 3, 3)
    out = np.full((3, 3), np.nan)
    for p in range(3):
        x = a[:, p, :]
        x = x[np.isfinite(x).all(axis=1)]
        if len(x) >= 1:
            s = np.sort(x, axis=0)
            n = len(s)
            out[p] = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return out


def colour_distance(x, y):
    """Delta E per body part with lightness at half weight, since shade changes lightness."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d * np.array([0.5, 1.0, 1.0])
    return np.sqrt((d * d).sum(axis=-1))


def summarize(features, tid, frames):
    rows = [features[(f, tid)] for f in frames if (f, tid) in features]
    if not rows:
        return np.full((3, 3), np.nan)
    a = np.asarray(rows, dtype=float)
    out = median_vec(a)
    counts = np.isfinite(a[:, :, 0]).sum(axis=0)
    out[counts < MIN_SAMPLES] = np.nan
    return out


def collect_calibration_pairs(geo, features):
    """Adjacent windows on the same track with no crossing in either window."""
    occluded = geo.occluded
    by_tid = defaultdict(list)
    for (f, tid) in features:
        by_tid[tid].append(f)
    pairs = []
    for tid in sorted(by_tid):
        fs = sorted(by_tid[tid])
        lo, hi = fs[0], fs[-1]
        for c in range(lo + WINDOW, hi - WINDOW + 1, 2 * WINDOW):
            if geo.crossings_between(tid, c - WINDOW, c + WINDOW - 1):
                continue
            left = fs[bisect.bisect_left(fs, c - WINDOW):bisect.bisect_left(fs, c)]
            right = fs[bisect.bisect_left(fs, c):bisect.bisect_left(fs, c + WINDOW)]
            if len(left) < MIN_SAMPLES or len(right) < MIN_SAMPLES:
                continue
            a = summarize(features, tid, left)
            b = summarize(features, tid, right)
            if np.isfinite(a).any() and np.isfinite(b).any():
                pairs.append((a, b))
    return pairs


def distance(a, b, model):
    """RMS standardised chroma/light difference, using channels and body parts seen on both sides."""
    scale = np.asarray(model["scale"], dtype=float)
    d = (np.asarray(a, float) - np.asarray(b, float)) / scale
    parts = []
    for p in range(3):
        z = d[p, 1:] if model.get("chroma_only", True) else d[p]
        if np.isfinite(z).all():
            parts.append(float(np.mean(z * z)))
    if not parts:
        return float("nan")
    return float(np.sqrt(np.mean(parts)))


def calibrate(pairs, features=None):
    """Derive thresholds only from adjacent windows of the same track away from crossings."""
    if not pairs:
        return dict(scale=[[1.0] * 3 for _ in range(3)], threshold=1e9, distinct=1e9,
                    n_pairs=0, chroma_only=True)
    A = np.asarray([a for a, _ in pairs], float)
    B = np.asarray([b for _, b in pairs], float)
    scale = np.ones((3, 3))
    for p in range(3):
        for c in range(3):
            x = np.abs(A[:, p, c] - B[:, p, c])
            x = x[np.isfinite(x)]
            if len(x):
                # Median absolute difference -> robust standard deviation.
                scale[p, c] = max(1.0, float(np.median(x)) / 0.6745)
    # Lightness changes with shadows; retain chroma as the identifier.
    model = dict(scale=np.round(scale, 4).tolist(), chroma_only=True)
    scores = np.asarray([distance(a, b, model) for a, b in pairs], float)
    scores = scores[np.isfinite(scores)]
    model["distinct"] = float(np.percentile(scores, 95))
    model["threshold"] = float(np.percentile(scores, 99))
    model["n_pairs"] = len(pairs)
    return model


class CachedGeometry:
    """Runtime view of geometry saved by the offline preparation."""

    def __init__(self, cache):
        self.events = cache["events"]
        self.by_track = defaultdict(list)
        self.occluded = set()
        for e in self.events:
            self.by_track[e["a"]].append(e)
            self.by_track[e["b"]].append(e)
            for f in range(e["start"], e["end"] + 1):
                self.occluded.add((f, e["a"]))
                self.occluded.add((f, e["b"]))

    def crossings_between(self, tid, lo, hi):
        return [e for e in self.by_track.get(tid, ()) if e["start"] <= hi and e["end"] >= lo]



def sustained(frames):
    fs = sorted(set(frames))
    return len(fs) >= READ_MIN and fs[-1] - fs[0] >= READ_SPAN


def strong_sequence(tid, frames, reads, roster, single=None):
    """One strong full-number read per frame. Single digits need validated lone-digit geometry."""
    if isinstance(reads, ReadIndex) and tid not in reads.by_tid:
        return []
    memo_key = None
    if isinstance(reads, ReadIndex):
        memo_key = (tid, id(frames), id(roster), id(single))
        cached = reads.memo.get(memo_key)
        if cached is not None and cached[0] is frames:
            return cached[1]
    out = []
    for f in _candidate_frames(tid, frames, reads):
        best = None
        for txt, cf in (reads.get(f"{f}:{tid}") or {}).get("reads", []):
            txt = str(txt)
            if not txt.isdigit() or txt not in roster or cf < READ_CONF:
                continue
            if len(txt) == 1:
                if not single or (f, tid, txt) not in single:
                    continue
            elif len(txt) != 2:
                continue
            if best is None or cf > best[1]:
                best = (txt, float(cf))
        if best:
            out.append((f, best[0]))
    if memo_key is not None:
        reads.memo[memo_key] = (frames, out)
    return out


def dominant_blocks(seq):
    """Sustained temporal segments of strong reads; isolated misreads do not end a segment."""
    # Start at the earliest sustained evidence: initial isolated reads are ignored.
    blocks = []
    counts = defaultdict(list)

    def initial_number():
        for end in range(len(seq)):
            seen = defaultdict(list)
            for f, n in seq[:end + 1]:
                seen[n].append(f)
            n = seq[end][1]
            if sustained(seen[n]):
                return n
        return None

    current = initial_number()
    if current is None:
        return []
    start = next(i for i, (_, n) in enumerate(seq) if n == current)
    block = [seq[start][0]]
    other = defaultdict(list)
    i = start + 1
    while i < len(seq):
        f, n = seq[i]
        if n == current:
            block.append(f)
            other.clear()
            i += 1
            continue
        other[n].append(f)
        if sustained(other[n]):
            blocks.append(dict(num=current, frames=block))
            first = other[n][0]
            current = n
            block = list(other[n])
            other.clear()
        i += 1
    blocks.append(dict(num=current, frames=block))
    return [b for b in blocks if sustained(b["frames"])]


def choose_cut(geo, tid, last_x, first_y, partner=None):
    """Nearest same-team crossing between the last X read and first Y read, else midpoint."""
    mid = (last_x + first_y) / 2.0
    lo, hi = last_x + 1, first_y
    candidates = []
    for e in geo.by_track.get(tid, ()):
        if e["end"] < lo or e["start"] > hi:
            continue
        other = e["b"] if e["a"] == tid else e["a"]
        if partner is not None and other != partner:
            continue
        cut = min(max((e["start"] + e["end"] + 1) // 2, lo), hi)
        candidates.append((abs(cut - mid), cut, e["id"]))
    if candidates:
        _, cut, eid = min(candidates)
        return int(cut), "crossing", eid
    return int(math.floor(mid)) + 1, "midpoint", None


class ReadIndex(dict):
    """Reads plus a per-track index; values are the original read records."""

    def __init__(self, reads):
        super().__init__(reads)
        self.by_tid = defaultdict(list)
        for k in reads:
            f, tid = k.split(":")
            self.by_tid[int(tid)].append(int(f))
        for fs in self.by_tid.values():
            fs.sort()
        self.memo = {}


def _candidate_frames(tid, frames, reads):
    if not isinstance(reads, ReadIndex) or not frames:
        return frames
    fs = reads.by_tid.get(tid, [])
    available = fs[bisect.bisect_left(fs, frames[0]):bisect.bisect_right(fs, frames[-1])]
    if not available:
        return []
    if len(available) * 4 > len(frames):
        present = set(available)
        return [f for f in frames if f in present]
    # Keep original order; piece frames are sorted.
    out = []
    for f in available:
        j = bisect.bisect_left(frames, f)
        if j < len(frames) and frames[j] == f:
            out.append(f)
    return out


def read_switches(tid, frames, reads, roster, geo, single=None):
    seq = strong_sequence(tid, frames, reads, roster, single)
    blocks = dominant_blocks(seq)
    cuts = []
    for a, b in zip(blocks, blocks[1:]):
        if a["num"] == b["num"]:
            continue
        last_x, first_y = a["frames"][-1], b["frames"][0]
        if last_x >= first_y:
            continue
        left = [(f, n) for f, n in seq if a["frames"][0] <= f <= last_x]
        right = [(f, n) for f, n in seq if first_y <= f <= b["frames"][-1]]
        if (sum(n == a["num"] for _, n in left) / max(1, len(left)) < READ_SHARE or
                sum(n == b["num"] for _, n in right) / max(1, len(right)) < READ_SHARE):
            continue
        cut, where, eid = choose_cut(geo, tid, last_x, first_y)
        cuts.append(dict(frame=cut, reason="number", kind="read_switch", before=a["num"],
                         after_num=b["num"], last_before=last_x, first_after=first_y,
                         location=where, event=eid))
    return cuts


def _finite(*xs):
    return all(x is not None and math.isfinite(float(x)) for x in xs)


def cluster_events(geo, tid):
    """Merge overlapping or adjacent crossing events of one track into one encounter."""
    out = []
    for e in sorted(geo.by_track.get(tid, ()), key=lambda e: (e["start"], e["end"])):
        other = e["b"] if e["a"] == tid else e["a"]
        if out and e["start"] - out[-1]["end"] <= MERGE_GAP:
            out[-1]["end"] = max(out[-1]["end"], e["end"])
            out[-1]["others"].add(other)
            out[-1]["events"].append(e["id"])
        else:
            out.append(dict(start=e["start"], end=e["end"], others={other}, events=[e["id"]]))
    return out


class Index:
    def __init__(self, cache):
        self.geo = CachedGeometry(cache)
        self.features = cache["features"]
        self.model = cache["model"]
        self.boxes = cache["boxes"]
        self.by_tid = defaultdict(list)
        for f, tid in self.features:
            self.by_tid[tid].append(f)
        for fs in self.by_tid.values():
            fs.sort()
        self.encounters = {}

    def encounter_list(self, tid):
        if tid not in self.encounters:
            self.encounters[tid] = cluster_events(self.geo, tid)
        return self.encounters[tid]

    def summary(self, tid, lo, hi):
        if hi < lo:
            return np.full((3, 3), np.nan)
        fs = self.by_tid.get(tid, [])
        part = fs[bisect.bisect_left(fs, lo):bisect.bisect_right(fs, hi)]
        occ = self.geo.occluded
        return summarize(self.features, tid, [f for f in part if (f, tid) not in occ])


def _piece_key(p):
    return (p["tid"], tuple(p["frames"]))


class _Recorder(Index):
    """Offline index that records every appearance window the correction asks for."""

    def __init__(self, cache):
        super().__init__(cache)
        self.recorded = {}

    def summary(self, tid, lo, hi):
        key = (tid, lo, hi)
        if key not in self.recorded:
            self.recorded[key] = super().summary(tid, lo, hi)
        return self.recorded[key]


class LookupIndex(Index):
    """Timed-stage index: appearance windows and crossings were built offline."""

    def __init__(self, cache):
        self.cached = cache
        self.geo = CachedGeometry.__new__(CachedGeometry)
        self.geo.events = []
        self.geo.by_track = defaultdict(list, cache["by_track"])
        self.geo.occluded = set()
        self.features = {}
        self.model = cache["model"]
        self.boxes = cache["boxes"]
        self.summaries = cache["summaries"]
        self.encounters = cache["encounters"]

    def encounter_list(self, tid):
        return self.encounters.get(tid, [])

    def summary(self, tid, lo, hi):
        try:
            return self.summaries[(tid, lo, hi)]
        except KeyError:
            raise KeyError(f"offline appearance lookup has no window {(tid, lo, hi)}; rebuild the offline cache") from None


def build_lookup(D, cache, reads, roster, single=None, carry_links=None):
    """One-time offline pass: gather shoe/sock/hair summaries around each piece's crossings."""
    rec = _Recorder(cache)
    appearance = {}
    for p in D["pieces"]:
        appearance[_piece_key(p)] = appearance_cuts(rec, p)

    # Boundary windows do not depend on which names are drawn; record every
    # structurally possible boundary so the timed stage never recomputes them.
    pieces = D["pieces"]
    by_tid = defaultdict(list)
    for i, p in enumerate(pieces):
        by_tid[p["tid"]].append(i)
    pairs = [(l["src_piece"], l["piece"]) for l in (carry_links or [])]
    for tid, ids in by_tid.items():
        ids.sort(key=lambda i: pieces[i]["start"])
        pairs.extend(zip(ids, ids[1:]))
    for a, b in pairs:
        if a >= len(pieces) or b >= len(pieces):
            continue
        pa, pb = pieces[a], pieces[b]
        left, right = (pa, pb) if pa["start"] <= pb["start"] else (pb, pa)
        lo, hi = left["end"], right["start"]
        near = rec.geo.crossings_between(pa["tid"], min(lo, hi) - MERGE_GAP, max(lo, hi) + MERGE_GAP)
        near += rec.geo.crossings_between(pb["tid"], min(lo, hi) - MERGE_GAP, max(lo, hi) + MERGE_GAP)
        if near:
            rec.summary(left["tid"], max(left["start"], left["end"] - WINDOW + 1), left["end"])
            rec.summary(right["tid"], right["start"], min(right["end"], right["start"] + WINDOW - 1))

    # Assignment only reads boxes on pieces that some variant splits.
    ri = reads if isinstance(reads, ReadIndex) else ReadIndex(reads)
    roster_set = {str(x) for x in roster}
    needed = set()
    for i, p in enumerate(pieces):
        if appearance[_piece_key(p)] or read_switches(p["tid"], p["frames"], ri, roster_set, rec.geo, single):
            needed.add(i)
    for r in pairwise_conflicts(_DataIndex(D), rec, ri, roster_set, single):
        needed.add(r["a"])
        needed.add(r["b"])
    boxes = {}
    for i in sorted(needed):
        p = pieces[i]
        for f in p["frames"]:
            k = (f, p["tid"])
            if k in rec.boxes:
                boxes[k] = rec.boxes[k]

    return dict(
        lookup=True,
        model=cache["model"],
        summaries=rec.recorded,
        encounters={tid: rec.encounter_list(tid) for tid in sorted({p["tid"] for p in pieces})},
        appearance_pieces=[bool(appearance[_piece_key(p)]) for p in pieces],
        by_track=dict(rec.geo.by_track),
        boxes=boxes,
        pieces_signature=_pieces_signature(pieces),
    )


def _pieces_signature(pieces):
    import hashlib
    h = hashlib.sha256()
    for p in pieces:
        fs = p["frames"]
        h.update(repr((p["tid"], p.get("start"), p.get("end"), len(fs), fs[0] if fs else None,
                       fs[-1] if fs else None)).encode())
    return h.hexdigest()


def appearance_conflict(ix, before, after, partners=()):
    """Compare appearances across a crossing.

    A change beyond 99% of normal within-player variation is enough on its own.
    A change beyond 95% is enough when the new appearance instead matches a
    crossing partner, or a partner after the crossing matches the old appearance.
    """
    m = ix.model
    d = distance(before, after, m)
    if not math.isfinite(d):
        return False, dict(distance=None)
    ev = dict(distance=round(d, 3))
    if d > m["threshold"]:
        ev["basis"] = "large_change"
        return True, ev
    if d <= m["distinct"]:
        return False, ev
    for other, ob, oa in partners:
        sep = distance(before, ob, m)
        to_other = distance(after, ob, m)
        if _finite(sep, to_other) and sep > m["distinct"] and to_other < d and to_other <= m["distinct"]:
            ev.update(basis="matches_crossing_partner", partner=other, partner_distance=round(to_other, 3))
            return True, ev
        back = distance(before, oa, m)
        partner_after = distance(after, oa, m)
        # If the partner already resembled this player before the crossing, its later
        # resemblance is not evidence that this player's identity moved to the partner.
        # Missing pre-crossing appearance leaves the existing check unchanged.
        partner_was_similar = _finite(sep) and sep <= m["distinct"]
        if (not partner_was_similar and _finite(back, partner_after) and back < d
                and back <= m["distinct"] and partner_after > m["distinct"]):
            ev.update(basis="partner_continues_original", partner=other, partner_distance=round(back, 3))
            return True, ev
    return False, ev


def appearance_cuts(ix, piece):
    tid = piece["tid"]
    frames = piece["frames"]
    if not frames:
        return []
    start, end = frames[0], frames[-1]
    enc = ix.encounter_list(tid)
    cuts = []
    lower = start
    for k, e in enumerate(enc):
        es, ee = e["start"], e["end"]
        if ee <= start or es >= end:
            continue
        next_start = enc[k + 1]["start"] if k + 1 < len(enc) else end + 1
        before = ix.summary(tid, max(lower, es - WINDOW), es - 1)
        after = ix.summary(tid, ee + 1, min(end, ee + WINDOW, next_start - 1))
        # If the following encounter leaves too few samples, use samples after it only
        # when the immediately following window had none; occlusion frames remain excluded.
        if not np.isfinite(after).any():
            after = ix.summary(tid, ee + 1, min(end, ee + WINDOW))
        if not np.isfinite(before).any() and k > 0:
            before = ix.summary(tid, max(start, es - WINDOW), es - 1)
        partners = []
        for o in sorted(e["others"]):
            ob = ix.summary(o, es - WINDOW, es - 1)
            oa = ix.summary(o, ee + 1, ee + WINDOW)
            partners.append((o, ob, oa))
        bad, ev = appearance_conflict(ix, before, after, partners)
        if not bad:
            continue
        cut = locate_jump(ix, tid, frames, es, ee)
        if cut is not None and start < cut <= end:
            cuts.append(dict(frame=cut, reason="appearance", kind="crossing_appearance",
                             crossing=[es, ee], partners=sorted(e["others"]), events=e["events"], **ev))
            lower = cut
    return cuts


def locate_jump(ix, tid, frames, es, ee):
    """Place the cut at the largest normalised box change inside the encounter."""
    best = None
    best_score = -1.0
    i0 = max(1, bisect.bisect_left(frames, es))
    i1 = bisect.bisect_right(frames, ee)
    for i in range(i0, min(len(frames), i1 + 1)):
        a = ix.boxes.get((frames[i - 1], tid))
        b = ix.boxes.get((frames[i], tid))
        if a is None or b is None:
            continue
        ba, bb = a[3], b[3]
        h = max(1.0, ((ba[3] - ba[1]) + (bb[3] - bb[1])) / 2.0)
        score = (abs(ba[1] - bb[1]) + abs(ba[3] - bb[3]) +
                 abs((ba[0] + ba[2]) - (bb[0] + bb[2])) / 2.0) / h
        if score > best_score:
            best_score = score
            best = frames[i]
    if best is None or best <= frames[0]:
        mid = (es + ee + 1) // 2
        j = bisect.bisect_left(frames, mid)
        best = frames[j] if 0 < j < len(frames) else None
    return best


def segment_identity(ix, tid, frames, reads, roster, single=None):
    """Name one segment only from reads taken inside that segment, with v6.1k voting."""
    votes = Counter()
    clean = defaultdict(list)
    for f in _candidate_frames(tid, frames, reads):
        for txt, cf in (reads.get(f"{f}:{tid}") or {}).get("reads", []):
            txt = str(txt)
            if not txt.isdigit() or txt not in roster or cf < 0.55:
                continue
            if len(txt) == 1:
                if not single or (f, tid, txt) not in single:
                    continue
            elif len(txt) != 2:
                continue
            votes[txt] += float(cf)
            if cf >= READ_CONF:
                clean[txt].append(f)
    if not votes:
        return None
    total = sum(votes.values())
    top, w = votes.most_common(1)[0]
    if not (w >= 2.0 and w / total >= 0.65):
        return None
    distinct = sorted(set(clean[top]))
    if len(distinct) < 2 or distinct[-1] - distinct[0] < 15:
        return None
    full = {k: len(v) for k, v in clean.items()}
    if any(k != top and n >= 2 and n >= full.get(top, 0) for k, n in full.items()):
        return None
    return top


def _piece_label(D, p):
    cache = None
    if isinstance(D, _DataIndex):
        cache = D.labels
        if id(p) in cache:
            return cache[id(p)]
    c = Counter()
    get = D["drawn"].get
    tid = p["tid"]
    for f in p["frames"]:
        v = get((f, tid))
        if v is not None:
            l = str(v[0]) if isinstance(v, (tuple, list)) else str(v)
            c[l] += 1
    result = c.most_common(1)[0][0] if c else None
    if cache is not None:
        cache[id(p)] = result
    return result


class _DataIndex(dict):
    def __init__(self, data):
        super().__init__(data)
        self.labels = {}


def _support(tid, frames, reads, num):
    n = 0.0
    for f in _candidate_frames(tid, frames, reads):
        for txt, cf in (reads.get(f"{f}:{tid}") or {}).get("reads", []):
            txt = str(txt)
            if txt == num and cf >= 0.55:
                n += float(cf) * (2.0 if len(txt) == 2 else 1.0)
    return n


def pairwise_conflicts(D, ix, reads, roster, single=None):
    """A carries X but reads Y; another same-team track B reads X at the same time."""
    geo = ix.geo
    pieces = D["pieces"]
    blocks = [dominant_blocks(strong_sequence(p["tid"], p["frames"], reads, roster, single))
              for p in pieces]
    labels = [_piece_label(D, p) for p in pieces]
    wanted = {b["num"] for bs in blocks for b in bs}
    holders = defaultdict(set)
    if wanted:
        get = D["drawn"].get
        for i, p in enumerate(pieces):
            tid = p["tid"]
            # A holder must carry the same majority label as the number being considered.
            want = labels[i]
            if want not in wanted:
                continue
            for f in p["frames"]:
                v = get((f, tid))
                if v is not None and label_of(v) == want:
                    holders[want].add(i)
                    break

    result = []
    used_b = set()
    for bi, bp in enumerate(pieces):
        for bb in blocks[bi]:
            x = bb["num"]
            bframes = bb["frames"]
            candidates = []
            for ai in sorted(holders.get(x, ())):
                if ai == bi:
                    continue
                ap = pieces[ai]
                if ap["tid"] == bp["tid"] or labels[ai] != x:
                    continue
                if ap["end"] < bp["start"] or bp["end"] > ap["end"]:
                    continue
                for bj, yb in enumerate(blocks[ai]):
                    y = yb["num"]
                    if y == x:
                        continue
                    yframes = yb["frames"]
                    # The contradictory readings must concern the same stretch of time:
                    # A does not return to X during B's evidence.
                    x_on_a = [f for bl in blocks[ai] if bl["num"] == x for f in bl["frames"]]
                    first_evidence = min(yframes[0], bframes[0])
                    last_evidence = max(yframes[-1], bframes[-1])
                    if any(first_evidence <= f <= last_evidence for f in x_on_a):
                        continue
                    prior_x = [f for f in x_on_a if f < first_evidence]
                    later_x = [f for f in x_on_a if f > last_evidence]
                    if later_x and prior_x:
                        continue
                    if later_x:
                        # Evidence runs the other way: A became X later. Skip this reverse case
                        # unless A carries X over the whole piece; it is handled symmetrically below.
                        continue
                    overlap_x = [f for f in bp["frames"]
                                 if label_of(D["drawn"].get((f, ap["tid"]))) == x]
                    if not overlap_x:
                        continue
                    # Require B's own X reads to coincide temporally with A's Y segment.
                    sep = max(0, yframes[0] - bframes[-1], bframes[0] - yframes[-1])
                    if sep > 3 * WINDOW:
                        continue

                    left = prior_x[-1] + 1 if prior_x else ap["start"]
                    right = first_evidence
                    pair = [e for e in geo.by_track.get(ap["tid"], ())
                            if bp["tid"] in (e["a"], e["b"]) and e["start"] <= right and e["end"] >= left]
                    if pair:
                        e = max(pair, key=lambda e: e["end"])
                        cut = min(max((e["start"] + e["end"] + 1) // 2, left), right)
                        where, eid = "crossing", e["id"]
                    else:
                        encounters = [e for e in geo.by_track.get(ap["tid"], ())
                                      if e["end"] >= left and e["start"] <= right]
                        if encounters:
                            e = max(encounters, key=lambda e: e["end"])
                            cut = min(max((e["start"] + e["end"] + 1) // 2, left), right)
                            where, eid = "crossing", e["id"]
                        else:
                            cut = (prior_x[-1] + right) // 2 + 1 if prior_x else max(ap["start"], bp["start"])
                            where, eid = "midpoint", None
                    # B may have independent earlier evidence of a different identity.
                    earlier_b = [bl for bl in blocks[bi] if bl["num"] != x and bl["frames"][-1] < bframes[0]]
                    if earlier_b and earlier_b[-1]["frames"][-1] >= cut:
                        continue
                    conflict_count = sum(1 for f in bframes
                                         if label_of(D["drawn"].get((f, ap["tid"]))) == x)
                    candidates.append((conflict_count, len(yframes), -ai, ai, int(cut), y, where, eid))
            if candidates:
                _, _, _, ai, cut, y, where, eid = max(candidates)
                key = (bi, x)
                if key in used_b:
                    continue
                used_b.add(key)
                result.append(dict(a=ai, b=bi, x=x, y=y, cut=cut, location=where, event=eid,
                                   b_first=bframes[0], b_last=bframes[-1]))
    return result


def correct(D, cache, reads, roster, mode="both", single=None, carry_links=None):
    """Return corrected payload and a report. mode: appearance, reads or both."""
    if mode not in ("appearance", "reads", "both"):
        raise ValueError(mode)
    if isinstance(cache, Index):
        ix = cache
    elif cache.get("lookup"):
        ix = LookupIndex(cache)
    else:
        ix = Index(cache)
    D = _DataIndex(D)
    if not isinstance(reads, ReadIndex):
        reads = ReadIndex(reads)
    geo = ix.geo
    roster = {str(x) for x in roster}
    pieces = D["pieces"]
    drawn0 = D["drawn"]
    cuts = defaultdict(dict)
    reassigned = []

    def add(i, c):
        p = pieces[i]
        f = c["frame"]
        fs = p["frames"]
        j = bisect.bisect_left(fs, f)
        if j <= 0 or j >= len(fs):
            return
        f = fs[j]
        c = dict(c, frame=f)
        if f not in cuts[i]:
            cuts[i][f] = c
        else:
            kinds = set(cuts[i][f].get("kinds", [cuts[i][f]["kind"]]))
            kinds.add(c["kind"])
            cuts[i][f] = dict(cuts[i][f], kinds=sorted(kinds))

    if isinstance(ix, LookupIndex):
        cache_data = ix.cached
        if _pieces_signature(pieces) != cache_data["pieces_signature"]:
            raise ValueError("offline appearance lookup does not match the input pieces; rebuild the offline cache")
    if mode in ("appearance", "both"):
        flags = ix.cached.get("appearance_pieces") if isinstance(ix, LookupIndex) else None
        for i, p in enumerate(pieces):
            if flags is not None and not flags[i]:
                continue
            for c in appearance_cuts(ix, p):
                add(i, c)
    if mode in ("reads", "both"):
        for i, p in enumerate(pieces):
            for c in read_switches(p["tid"], p["frames"], reads, roster, geo, single):
                add(i, c)
        reassigned = pairwise_conflicts(D, ix, reads, roster, single)
        for r in reassigned:
            for side in ("a", "b"):
                add(r[side], dict(frame=r["cut"], reason="number", kind="cross_track_reads",
                                  before=r["x"], after_num=r["y"] if side == "a" else r["x"],
                                  location=r["location"], event=r["event"]))

    drawn = dict(drawn0)
    new_pieces = []
    names = {}
    support = {}
    piece_map = {}
    segments = {}  # original piece -> list of (new index, segment)
    log = []

    def put(pi_new, p, name):
        new_pieces.append(p)
        names[pi_new] = name

    for i, p in enumerate(pieces):
        tid = p["tid"]
        fs = p["frames"]
        bounds = sorted(cuts.get(i, {}))
        segments[i] = []
        if not bounds:
            ni = len(new_pieces)
            put(ni, p, D["names"].get(i))
            support[ni] = D.get("clean_support", {}).get(i, {})
            segments[i].append((ni, fs))
            piece_map[i] = ni
            continue
        starts = [0] + [bisect.bisect_left(fs, c) for c in bounds] + [len(fs)]
        for a, b in zip(starts, starts[1:]):
            seg = fs[a:b]
            if not seg:
                continue
            ni = len(new_pieces)
            put(ni, dict(tid=tid, start=seg[0], end=seg[-1], frames=list(seg)), None)
            support[ni] = {}
            segments[i].append((ni, seg))
        log.extend(dict(tid=tid, piece=i, **cuts[i][c]) for c in bounds)

    forced = defaultdict(dict)  # new segment -> forced assignments
    for r in reassigned:
        ai, bi = r["a"], r["b"]
        for ni, seg in segments[ai]:
            if seg[0] >= r["cut"] or (seg[-1] >= r["cut"] and seg[0] < r["cut"]):
                # The cut is at the beginning of a segment whenever it lies inside A's piece.
                if seg[0] >= r["cut"] or r["cut"] <= pieces[ai]["start"]:
                    forced[ni]["conflict"] = r["x"]
        for ni, seg in segments[bi]:
            if seg[0] <= r["b_first"] <= seg[-1]:
                if seg[0] >= r["cut"] or r["cut"] <= pieces[bi]["start"]:
                    forced[ni]["assign"] = r["x"]
                else:
                    # B starts before the cut and had no existing split there cannot happen
                    # because add() splits B. Keep only the post-cut portion by assertion.
                    raise AssertionError("receiving piece was not split at the swap point")

    changed_segments = []
    for i, p in enumerate(pieces):
        has_forced = any(ni in forced for ni, _ in segments[i])
        if not cuts.get(i) and not has_forced:
            continue
        tid = p["tid"]
        original = _piece_label(D, p)
        segs = segments[i]
        own = [segment_identity(ix, tid, seg, reads, roster, single) for _, seg in segs]

        # Find the segment that best supports a name that was carried into this piece.
        anchor = None
        if original is not None and not any(n == original for n in own):
            scores = [_support(tid, seg, reads, original) for _, seg in segs]
            if max(scores) > 0:
                anchor = int(np.argmax(scores))
            else:
                src = Counter(v[1] for f in p["frames"]
                              if isinstance((v := drawn0.get((f, tid))), tuple))
                kind = src.most_common(1)[0][0] if src else ""
                anchor = len(segs) - 1 if kind == "carry_backward" else 0

        for k, (ni, seg) in enumerate(segs):
            name = own[k]
            fc = forced.get(ni, {})
            if "assign" in fc:
                name = fc["assign"]
            elif name is None and anchor == k:
                name = original
            if "conflict" in fc and name == fc["conflict"]:
                name = None
            # Creating a single-digit name belongs to the existing single-digit stage,
            # which also checks the team's kit. A correction may keep or transfer an
            # existing single-digit name, but it must not create a new one.
            if name is not None and len(str(name)) == 1 and name != original and "assign" not in fc:
                name = None
            changed_segments.append((ni, tid, seg, name, i))

    # Remove every old label from changed segments before assigning new ones.
    for ni, tid, seg, name, i in changed_segments:
        for f in seg:
            if (f, tid) in drawn:
                drawn[(f, tid)] = None

    # Stop carried names that originated from a changed segment and no longer match it.
    barrier_removed = []
    changed_orig = {i for i in cuts if cuts[i]}
    if carry_links and changed_segments:
        seg_labels = {}
        for ni, tid, seg, name, i in changed_segments:
            seg_labels[ni] = name

        def label_at_original_end(i, end):
            for ni, seg in segments[i]:
                f = seg[-1] if end == "end" else seg[0]
                if (f == pieces[i]["frames"][-1] and end == "end") or (f == pieces[i]["frames"][0] and end == "start"):
                    if ni in seg_labels:
                        return seg_labels[ni]
                    return label_of(drawn.get((f, pieces[i]["tid"])))
            return None

        for _ in range(3):
            progress = False
            for link in carry_links:
                src, dst, num = link["src_piece"], link["piece"], str(link["num"])
                if src not in changed_orig or dst >= len(pieces):
                    continue
                sp, dp = pieces[src], pieces[dst]
                end = "end" if sp["start"] <= dp["start"] else "start"
                if label_at_original_end(src, end) == num:
                    continue
                removed = 0
                for f in dp["frames"]:
                    v = drawn.get((f, dp["tid"]))
                    if (isinstance(v, tuple) and str(v[0]) == num and
                            (str(v[1]).startswith("carry_") or v[1] == "pan_compensated_rejoin")):
                        drawn[(f, dp["tid"])] = None
                        removed += 1
                if removed:
                    barrier_removed.append(dict(piece=dst, tid=dp["tid"], source=src, num=num,
                                                frames=removed, reason="source segment changed"))
                    changed_orig.add(dst)
                    progress = True
            if not progress:
                break

    # Appearance check on existing boundaries where a name was stitched or carried across a crossing.
    if mode in ("appearance", "both"):
        by_tid_pieces = defaultdict(list)
        for i, p in enumerate(pieces):
            by_tid_pieces[p["tid"]].append(i)
        links = list(carry_links or [])
        for tid, ids in by_tid_pieces.items():
            ids.sort(key=lambda i: pieces[i]["start"])
            for a, b in zip(ids, ids[1:]):
                x, y = pieces[a], pieces[b]
                lx, ly = _piece_label(D, x), _piece_label(D, y)
                if lx is not None and lx == ly:
                    links.append(dict(src_piece=a, piece=b, num=lx, same_track=True))
        for link in links:
            a, b = link["src_piece"], link["piece"]
            if a >= len(pieces) or b >= len(pieces):
                continue
            pa, pb = pieces[a], pieces[b]
            if pa["start"] <= pb["start"]:
                left, right = pa, pb
            else:
                left, right = pb, pa
            lo, hi = left["end"], right["start"]
            near = geo.crossings_between(pa["tid"], min(lo, hi) - MERGE_GAP, max(lo, hi) + MERGE_GAP)
            near += geo.crossings_between(pb["tid"], min(lo, hi) - MERGE_GAP, max(lo, hi) + MERGE_GAP)
            if not near:
                continue
            ba = ix.summary(left["tid"], max(left["start"], left["end"] - WINDOW + 1), left["end"])
            bb = ix.summary(right["tid"], right["start"], min(right["end"], right["start"] + WINDOW - 1))
            bad, ev = appearance_conflict(ix, ba, bb)
            if not bad:
                continue
            num = str(link["num"])
            # Remove only a carried/rejoined name, never the source's direct identification.
            target = b
            if link.get("same_track"):
                sa = _support(pa["tid"], pa["frames"], reads, num)
                sb = _support(pb["tid"], pb["frames"], reads, num)
                target = b if sb <= sa else a
            pt = pieces[target]
            removed = 0
            for f in pt["frames"]:
                v = drawn.get((f, pt["tid"]))
                if isinstance(v, tuple) and str(v[0]) == num and (
                        str(v[1]).startswith("carry_") or v[1] == "pan_compensated_rejoin"):
                    drawn[(f, pt["tid"])] = None
                    removed += 1
            if removed:
                barrier_removed.append(dict(piece=target, tid=pt["tid"], source=a, num=num,
                                            frames=removed, reason="appearance at crossing boundary",
                                            events=sorted({e["id"] for e in near}), **ev))

    occupied = defaultdict(dict)
    active_frames = {f for _, _, seg, _, _ in changed_segments for f in seg}
    if active_frames:
        for (f, tid), v in drawn.items():
            if f in active_frames and v is not None:
                occupied[(f, label_of(v))][tid] = True

    # Assign segments with stronger direct evidence first.
    def priority(item):
        ni, tid, seg, name, i = item
        return (-_support(tid, seg, reads, name) if name is not None else 0, ni)

    blocked = 0
    holder_reads = {}
    for ni, tid, seg, name, i in sorted(changed_segments, key=priority):
        names[ni] = name
        if name is None:
            continue
        cs = Counter()
        for f in seg:
            for txt, cf in (reads.get(f"{f}:{tid}") or {}).get("reads", []):
                if str(txt) == name and cf >= READ_CONF:
                    cs[name] += 1
        support[ni] = dict(cs)
        old_name = _piece_label(D, pieces[i])
        for f in seg:
            key = (f, tid)
            box = ix.boxes.get(key)
            if box is None:
                continue
            team, conf, staff, _ = box
            if team != "A" or staff:
                continue
            old = drawn0.get(key)
            # The base team gate removed this name; do not put a name back here.
            if key in drawn0 and old is None:
                continue
            if old_name == name:
                # Same name on this side: keep exactly the frames that already carried it,
                # including low-confidence frames the base already labelled.
                if old is None:
                    continue
            elif conf < CONF_MIN:
                continue
            clash = [t for t in occupied.get((f, name), {}) if t != tid]
            if clash:
                # If the unchanged holder contradicts its own local reads, this segment may take over.
                holder = clash[0]
                hp = D["piece_of"].get((holder, f))
                moved = False
                if hp is not None and support.get(ni, {}).get(name, 0) >= READ_MIN:
                    hs = pieces[hp]
                    hk = (hp, holder, name)
                    counts = holder_reads.get(hk)
                    if counts is None:
                        h_other = 0
                        h_same = 0
                        for g in hs["frames"]:
                            for txt, cf in (reads.get(f"{g}:{holder}") or {}).get("reads", []):
                                if cf >= READ_CONF and str(txt).isdigit() and len(str(txt)) == 2:
                                    if str(txt) == name:
                                        h_same += 1
                                    else:
                                        h_other += 1
                        counts = holder_reads[hk] = (h_other, h_same)
                    h_other, h_same = counts
                    if h_other >= READ_MIN and h_same == 0:
                        for t in clash:
                            drawn[(f, t)] = None
                            occupied[(f, name)].pop(t, None)
                        moved = True
                if not moved:
                    blocked += 1
                    continue
            drawn[key] = (name, old[1]) if old is not None and label_of(old) == name else (name, "v6_19_" + mode)
            occupied[(f, name)][tid] = True

    if any(cuts.values()):
        piece_of = {}
        for ni, p in enumerate(new_pieces):
            for f in p["frames"]:
                piece_of[(p["tid"], f)] = ni
    else:
        piece_of = D["piece_of"]

    split_log = [dict(row, cuts=list(row.get("cuts") or [])) for row in D.get("split_log", [])]
    by_log = {row["tid"]: row for row in split_log}
    for c in log:
        row = by_log.get(c["tid"])
        if row is None:
            row = dict(tid=c["tid"], n_pieces=1, cuts=[], pieces=[])
            split_log.append(row)
            by_log[c["tid"]] = row
        row["cuts"].append({k: v for k, v in c.items() if k != "tid"})
        row["cuts"].sort(key=lambda c: c["frame"])
    changed_tids = {c["tid"] for c in log}
    if changed_tids:
        tp = defaultdict(list)
        for p in new_pieces:
            if p["tid"] in changed_tids:
                tp[p["tid"]].append(p)
        for tid in changed_tids:
            ps = sorted(tp[tid], key=lambda p: p["start"])
            by_log[tid]["n_pieces"] = len(ps)
            by_log[tid]["pieces"] = [[p["start"], p["end"], len(p["frames"])] for p in ps]

    out = dict(D)
    out.update(drawn=drawn, pieces=new_pieces, piece_of=piece_of, names=names,
               clean_support=support, split_log=split_log)
    reasons = Counter(D.get("reasons", {}))
    for c in log:
        reasons[c["reason"]] += 1
    out["reasons"] = dict(reasons)

    appearance_events = set()
    for c in log:
        if "crossing_appearance" in c.get("kinds", [c["kind"]]):
            appearance_events.add((c["tid"], c["frame"]))
    event_ids = set()
    for c in log:
        if "crossing_appearance" in c.get("kinds", [c["kind"]]):
            event_ids.add(tuple(c.get("events", [])))
    changed = 0
    for k, v in drawn.items():
        if drawn0.get(k) != v and label_of(drawn0.get(k)) != label_of(v):
            changed += 1
    report = dict(
        mode=mode,
        splits=len(log),
        splits_by_kind=dict(Counter(k for c in log for k in c.get("kinds", [c["kind"]]))),
        appearance_crossings=len(appearance_events),
        pairwise_conflicts=len(reassigned),
        boundary_refusals=len(barrier_removed),
        duplicate_assignments_blocked=blocked,
        changed_frames=changed,
        cuts=log,
        reassignments=[dict(r, a_tid=pieces[r["a"]]["tid"], b_tid=pieces[r["b"]]["tid"]) for r in reassigned],
        boundaries=barrier_removed,
    )
    return out, report
