"""Name conservation after the naming chain.

A named team A player does not vanish from the pitch. This stage restores names in two places:
- continuity: a name that stops on a continuous track only because of a kit-colour reading,
  with no overlapping player and no confident conflicting read;
- restarts and crossings: a named track that ends and an unnamed team A track that starts within
  running reach. Per-player appearance signatures, learned from confidently named frames of the
  same game, decide who is who.

Existing labels are never changed and a name is never drawn twice in one frame.
"""
import bisect
import itertools
import json
import math
import os
import pickle
import sys
from collections import Counter, defaultdict
from operator import itemgetter

import numpy as np

MIN_CONF = 0.30
READ_CONF = 0.80
READ_SPAN = 15
WINDOW = 15          # half a second either side of a drop
SAMPLE = 30          # one second of appearance after a restart
MAX_GAP = 45         # frames a player may be missing before a restart is still linked
SPEED_MPS = 7.0
MARGIN_M = 1.5
MATCH = 1.5
STOP = 2.2
CROWD = 3            # teammates within 3 m that make a single restart unsafe
MIN_SOURCE = 10
MIN_SAMPLES = 3
CONFIDENT = ("piece_confirmed", "single_digit_clean")
SOURCE = "name_conserved"
BACKFILL_SOURCE = "name_backfilled"
EDGE_MARGIN = 0.06   # share of the frame width or height that counts as a frame edge
PAN_WINDOW_S = 10.0  # seconds a camera pan may keep a player who left at an edge off screen
GAP_BREAK = 10       # frames missing before a track counts as gone


def label_of(v):
    if v is None:
        return None
    if type(v) is tuple:
        x = v[0]
        return x if type(x) is str else str(x)
    return str(v[0] if isinstance(v, (tuple, list)) else v)


def source_of(v):
    return v[1] if isinstance(v, (tuple, list)) and len(v) > 1 else None


def team_labels(X, part):
    X = np.asarray(X, float).reshape(-1, 3)
    mu, sd, C = (np.asarray(part[k], float) for k in ("mu", "sd", "centres"))
    team = np.array(part["team"])
    out = np.full(len(X), None, dtype=object)
    ok = ~np.isnan(X).any(1)
    if ok.any():
        z = (X[ok] - mu) / sd
        out[ok] = team[((z[:, None] - C[None]) ** 2).sum(2).argmin(1)]
    return out


def nanmedian(X):
    X = np.asarray(X, float)
    S = np.sort(X, axis=0)          # NaNs sort last
    n = np.count_nonzero(~np.isnan(S), axis=0)
    cols = np.arange(S.shape[1])
    lo = S[np.maximum(n - 1, 0) // 2, cols]
    hi = S[np.minimum(n // 2, len(S) - 1), cols]
    return np.where(n > 0, (lo + hi) / 2, np.nan)


def by_track(fi, tid):
    """Stable order of rows grouped by track, keeping frame order inside each track."""
    key = tid.astype(np.int64) * (1 << 32) + fi
    if np.any(np.diff(key) < 0):
        return np.argsort(key, kind="stable")
    return None


class Series:
    """Per-track rows sorted by frame."""

    def __init__(self, fi, tid, values, ordered=False):
        if not ordered:
            order = by_track(fi, tid)
            if order is not None:
                fi, tid, values = fi[order], tid[order], values[order]
        self.v = values
        self.fi = fi
        self.tid = tid
        self.span = {}
        if len(tid):
            cut = (np.flatnonzero(np.diff(tid)) + 1).tolist()
            starts, ends = [0] + cut, cut + [len(tid)]
            self.span = {t: (a, b) for t, a, b in zip(tid[starts].tolist(), starts, ends)}

    def rows(self, tid, lo, hi):
        s = self.span.get(tid)
        if s is None:
            return self.v[:0], self.fi[:0]
        f = self.fi[s[0]:s[1]]
        a, b = np.searchsorted(f, lo), np.searchsorted(f, hi, "right")
        return self.v[s[0] + a:s[0] + b], f[a:b]


class Reads:
    def __init__(self, reads, roster, indexed=False):
        self.by = reads if indexed else read_index(reads)
        self.roster = roster

    def counts(self, tid, lo, hi):
        rs = self.by.get(tid)
        out = defaultdict(list)
        if rs:
            i = bisect.bisect_left(rs, (lo, ""))
            while i < len(rs) and rs[i][0] <= hi:
                out[rs[i][1]].append(rs[i][0])
                i += 1
        return out

    def conflict(self, tid, lo, hi, name):
        """A sustained confident read of another number that outweighs reads of this name."""
        c = self.counts(tid, lo, hi)
        if not c:
            return None
        own = len(c.get(name, ()))
        for txt, fs in c.items():
            if txt == name or (len(txt) == 1 and txt in name):
                continue
            if len(txt) == 2 and txt not in self.roster:
                continue
            if len(fs) >= 2 and fs[-1] - fs[0] >= READ_SPAN and len(fs) > own:
                return txt
        return None


def member(x, sorted_frames):
    if not len(x) or not len(sorted_frames):
        return np.zeros(len(x), bool)
    i = np.minimum(np.searchsorted(sorted_frames, x), len(sorted_frames) - 1)
    return sorted_frames[i] == x


def hair_series(hair):
    return Series(hair[:, 0].astype(int), hair[:, 1].astype(int), hair[:, 2:8].astype(float))


def kit_series(bands):
    b = bands[bands[:, 3] == 0]
    return Series(b[:, 0].astype(int), b[:, 1].astype(int), b[:, 4:13].astype(float))


def pitch_index(arr):
    arr = arr[(arr[:, 4] > 0) & ~np.isnan(arr[:, 2])]
    pfi, ptid = arr[:, 0].astype(np.int64), arr[:, 1].astype(np.int64)
    pkey = ptid * (1 << 32) + pfi
    order = np.argsort(pkey, kind="stable")
    return pfi, ptid, arr[:, 2:4], pkey[order], arr[order, 2:4]


def overlap_index(overlap):
    out = defaultdict(list)
    for fi, tid in np.asarray(overlap).reshape(-1, 2).tolist():
        out[tid].append(fi)
    for v in out.values():
        v.sort()
    return dict(out)


def read_index(reads):
    by = defaultdict(list)
    for (tid, fi), rs in reads.items():
        for txt, cf in rs:
            txt = str(txt)
            if cf >= READ_CONF and txt.isdigit() and len(txt) <= 2:
                by[tid].append((fi, txt))
    for v in by.values():
        v.sort()
    return dict(by)


class Appearance:
    def __init__(self, hair, bands, boxes, kitrows=None):
        # hair: fi, tid, 6 values; bands: fi, tid, teamB, interp, 9 Lab
        self.hair = hair if isinstance(hair, Series) else hair_series(hair)
        self.kit = kitrows if kitrows is not None else kit_series(bands)
        self.boxes = boxes
        # Box height grows with image depth; compare each box with the typical height at that depth.
        pts = [(bb[3], bb[3] - bb[1]) for bx in boxes.values() for bb in itertools.islice(bx.values(), 0, None, 10)]
        P = np.asarray(pts, float).reshape(-1, 2)
        self.fit = None
        if len(P) > 50:
            x, y = P[:, 0], P[:, 1]
            mx, my = x.mean(), y.mean()
            var = ((x - mx) ** 2).sum()
            if var > 0:
                slope = ((x - mx) * (y - my)).sum() / var
                self.fit = (float(slope), float(my - slope * mx))

    def vector(self, tid, lo, hi, frames=None):
        h, hf = self.hair.rows(tid, lo, hi)
        k, kf = self.kit.rows(tid, lo, hi)
        if frames is not None:
            h = h[member(hf, frames)]
            k = k[member(kf, frames)]
        if len(h) < MIN_SAMPLES or len(k) < MIN_SAMPLES:
            return None
        hv = nanmedian(h)
        kv = nanmedian(k)
        return np.concatenate([hv, kv, [self.height(tid, lo, hi)]])

    def height(self, tid, lo, hi):
        get = self.boxes.get(tid, {}).get
        bbs = [bb for bb in map(get, range(lo, hi + 1, 3)) if bb is not None]
        if not bbs:
            return np.nan
        B = np.array(bbs, float)
        vals = B[:, 3] - B[:, 1]
        if self.fit is not None:
            vals = vals / np.maximum(10.0, self.fit[0] * B[:, 3] + self.fit[1])
        vals.sort()
        m = len(vals)
        if vals[-1] != vals[-1]:
            return float(np.median(vals))
        return float(vals[m // 2] if m % 2 else (vals[m // 2 - 1] + vals[m // 2]) / 2)


def learn_signatures(app, drawn, piece_of, pieces):
    """One signature per number from confidently named frames, and a within-player scale."""
    by = defaultdict(lambda: defaultdict(list))
    confident = frozenset(CONFIDENT)
    find = piece_of.get
    for (fi, tid), v in drawn.items():
        if v is None:
            continue
        src = v[1] if type(v) is tuple and len(v) > 1 else source_of(v)
        if src in confident:
            p = find((tid, fi))
            if p is not None:
                by[label_of(v)][p].append(fi)
    sigs, resid = {}, []
    for name, ps in by.items():
        vecs, weights = [], []
        for p, fs in ps.items():
            if len(fs) < MIN_SOURCE:
                continue
            fs = np.asarray(sorted(fs))
            v = app.vector(pieces[p]["tid"], int(fs[0]), int(fs[-1]), fs)
            if v is not None:
                vecs.append(v)
                weights.append(len(fs))
        if not vecs:
            continue
        V = np.array(vecs)
        s = nanmedian(V)
        sigs[name] = s
        if len(V) > 1:
            resid.extend(V - s)
    if not sigs:
        return {}, None
    S = np.array(list(sigs.values()))
    between = np.nanstd(S, 0)
    within = np.nanstd(np.array(resid), 0) if resid else between
    # Weight each feature by how well it separates players against its own noise.
    scale = np.where(within > 1e-6, within, np.nan)
    weight = np.clip(np.nan_to_num(between / scale), 0.25, 2.0)
    return sigs, (scale, weight)


def distance(a, b, model):
    if a is None or b is None or model is None:
        return math.inf
    scale, weight = model
    d = (a - b) / scale
    ok = np.isfinite(d)
    if ok.sum() < 4:
        return math.inf
    w = weight[ok]
    return float(np.sqrt((w * np.minimum(d[ok] ** 2, 16)).sum() / w.sum()))


def conserve(D, base, kit_report, tracks, inputs, ctx=None):
    """Return (drawn payload, report)."""
    drawn = dict(D["drawn"])
    pieces, piece_of = base["pieces"], base["piece_of"]
    suppressed = {tuple(x) for x in D.get("suppressed", ())}
    keepers = set(inputs.get("keepers", ()))
    team = inputs.get("team", "A")
    fps = inputs.get("fps", 29.97)

    boxes = defaultdict(dict)
    corrected = set()
    held_back = {tid for _, tid in suppressed}
    for fr in tracks["frames"]:
        fi = fr["win_frame"]
        for t in fr["tracks"]:
            if t.get("team") != team or t.get("staff") or not t.get("conf", 1) >= MIN_CONF:
                continue
            tid = t["track_id"]
            if tid in keepers or (tid in held_back and (fi, tid) in suppressed):
                continue
            boxes[tid][fi] = t["bbox"]
            if "team_corrected" in t and t["team_corrected"]:
                corrected.add((fi, tid))

    held = defaultdict(dict)
    duplicate_holders = defaultdict(list)
    pnames_map = defaultdict(set)
    for (fi, tid), v in drawn.items():
        if v is not None:
            nm = label_of(v)
            h = held[fi]
            if nm in h:
                duplicate_holders[fi].append((nm, h[nm]))
            h[nm] = tid
            pi = piece_of.get((tid, fi))
            if pi is not None:
                pnames_map[pi].add(nm)

    pre = inputs.get("prepared")
    pfi, ptid, axy, pkey, pxy = pre["pitch"] if pre else pitch_index(inputs["pitch"])

    def pos(fi, tid):
        k = tid * (1 << 32) + fi
        i = int(np.searchsorted(pkey, k))
        if i < len(pkey) and pkey[i] == k:
            return float(pxy[i, 0]), float(pxy[i, 1])
        return None

    model = inputs["cluster_model"]
    if pre:
        kitrows = pre["kitrows"]
    else:
        bands = inputs["bands"]
        kitrows = Series(bands[:, 0].astype(int), bands[:, 1].astype(int), bands[:, 4:13].astype(float))
    kit_cache = {}

    kit_models = {}

    def kit_team(x, key):
        part = kit_models.get(key)
        if part is None:
            part = model[key]
            part = kit_models[key] = (*(np.asarray(part[k], float) for k in ("mu", "sd", "centres")),
                                     np.array(part["team"]))
        mu, sd, C, teams = part
        if np.isnan(x).any():
            return None
        z = (x - mu) / sd
        return teams[((z - C) ** 2).sum(1).argmin()]

    def home_kit(p):
        if p not in kit_cache:
            pc = pieces[p]
            r, _ = kitrows.rows(pc["tid"], pc["start"], pc["end"])
            ok = False
            if len(r):
                m = nanmedian(r)
                ok = kit_team(m[0:3], "shirt") == team and kit_team(m[6:9], "sock") == team
            kit_cache[p] = ok
        return kit_cache[p]

    overlap = pre["overlap"] if pre else overlap_index(inputs["overlap"])

    def crossed(tid, lo, hi):
        fs = overlap.get(tid)
        if not fs:
            return False
        i = bisect.bisect_left(fs, lo)
        return i < len(fs) and fs[i] <= hi

    def teammate_crossed(tid, lo, hi):
        if not crossed(tid, lo, hi):
            return False
        mine = boxes.get(tid, {})
        for f in range(lo, hi + 1):
            bb = mine.get(f)
            if bb is None:
                continue
            for t, bx in boxes.items():
                o = bx.get(f)
                if o is not None and t != tid and iou(bb, o) >= 0.10:
                    return True
        return False

    reads = Reads(pre["reads"], set(inputs["roster"]), True) if pre else Reads(inputs["reads"], set(inputs["roster"]))
    log = dict(continuity=[], restarts=[], rejected=Counter())

    def put(tid, frames, name, source=SOURCE):
        n = 0
        for fi in frames:
            key = (fi, tid)
            if key in drawn or fi not in boxes.get(tid, ()) or name in held[fi]:
                continue
            drawn[key] = (name, source)
            held[fi][name] = tid
            pi = piece_of.get((tid, fi))
            if pi is not None:
                pnames_map[pi].add(name)
            n += 1
        return n

    # 1. Kit-colour interruptions inside a piece.
    for rec in kit_report.get("named", ()):
        tid, name = rec["tid"], str(rec["digit"])
        fs = sorted(rec.get("unsupported_frames") or ())
        runs = []
        for f in fs:
            if runs and f - runs[-1][-1] <= 4:
                runs[-1].append(f)
            else:
                runs.append([f])
        for run in runs:
            lo, hi = run[0], run[-1]
            p = piece_of.get((tid, lo))
            if p is None or piece_of.get((tid, hi)) != p:
                continue
            pc = pieces[p]
            names = {label_of(drawn.get((f, tid))) for f in pc["frames"]} - {None}
            if names != {name}:
                continue
            if crossed(tid, lo - WINDOW, hi + WINDOW):
                log["rejected"]["kit stretch at a crossing"] += 1
                continue
            if reads.conflict(tid, lo - WINDOW, hi + WINDOW, name):
                log["rejected"]["kit stretch with conflicting read"] += 1
                continue
            # A stretch cut off from the named part by a dropout keeps its own evidence rule.
            pf = pc["frames"]
            i0, i1 = bisect.bisect_left(pf, lo), bisect.bisect_right(pf, hi)
            if (i0 > 0 and lo - pf[i0 - 1] > 4) or (i1 < len(pf) and pf[i1] - hi > 4):
                log["rejected"]["kit stretch beside a dropout"] += 1
                continue
            before = pf[i0 - 1] if i0 > 0 else None
            after = pf[i1] if i1 < len(pf) else None
            if not any(f is not None and label_of(drawn.get((f, tid))) == name for f in (before, after)):
                log["rejected"]["kit stretch away from the name"] += 1
                continue
            n = put(tid, run, name)
            if n:
                log["continuity"].append(dict(tid=tid, name=name, start=lo, end=hi, frames=n, kind="kit_stretch"))

    # 2. Appearance cuts on a continuous track.
    by_tid = defaultdict(list)
    for i, pc in enumerate(pieces):
        by_tid[pc["tid"]].append(i)
    for ids in by_tid.values():
        ids.sort(key=lambda i: pieces[i]["start"])
    cuts = {row["tid"]: row.get("cuts") or [] for row in base.get("split_log", ())}
    for tid, ids in by_tid.items():
        for a, b in zip(ids, ids[1:]):
            pa, pb = pieces[a], pieces[b]
            if pb["start"] - pa["end"] > 4:
                continue
            between = [c for c in cuts.get(tid, ()) if pa["end"] <= c.get("frame", -1) <= pb["start"]]
            if not between or any(c.get("reason") != "appearance" or c.get("kind") for c in between):
                continue
            na = Counter(label_of(drawn.get((f, tid))) for f in pa["frames"])
            na.pop(None, None)
            if len(na) != 1 or sum(na.values()) < MIN_SOURCE:
                continue
            name = next(iter(na))
            if label_of(drawn.get((pa["end"], tid))) != name:
                continue
            if any(label_of(drawn.get((f, tid))) not in (None, name) for f in pb["frames"]):
                continue
            if not (home_kit(a) and home_kit(b)):
                log["rejected"]["appearance cut with other kit"] += 1
                continue
            if crossed(tid, pb["start"] - WINDOW, pb["start"] + WINDOW):
                log["rejected"]["appearance cut at a crossing"] += 1
                continue
            if reads.conflict(tid, pa["start"], pa["end"], name) or reads.conflict(tid, pb["start"], pb["end"], name):
                log["rejected"]["appearance cut with conflicting read"] += 1
                continue
            # Carry on through a brief dropout only when the box comes back within running reach.
            target = []
            prev = pa["end"]
            for f in pb["frames"]:
                gap = f - prev
                if gap > MAX_GAP or held.get(f, {}).get(name, tid) != tid:
                    break
                if gap > 4:
                    a0, a1 = pos(prev, tid), pos(f, tid)
                    if a0 is None or a1 is None or dist_m(a0, a1) > MARGIN_M + SPEED_MPS * gap / fps:
                        break
                    # Only a teammate crossing here could have swapped identity.
                    if teammate_crossed(tid, prev - WINDOW, f + WINDOW):
                        break
                target.append(f)
                prev = f
            n = put(tid, target, name)
            if n:
                log["continuity"].append(dict(tid=tid, name=name, start=pb["start"], end=target[-1], frames=n, kind="appearance_cut"))

    # 3. Restarts, crossings, and #25 backfill.
    app = Appearance(pre["hair"], None, boxes, pre["kit"]) if pre else Appearance(inputs["hair"], bands, boxes)
    sigs, amodel = learn_signatures(app, D["drawn"], piece_of, pieces)
    if ctx is not None:
        ctx.update(app=app, sigs=sigs, model=amodel, boxes=boxes)
    log["signatures"] = len(sigs)

    visible = {}
    for i, pc in enumerate(pieces):
        bx = boxes.get(pc["tid"])
        if bx:
            fs = [f for f in pc["frames"] if f in bx]
            if fs:
                visible[i] = fs

    def reach(gap):
        return MARGIN_M + SPEED_MPS * max(gap, 0) / fps

    if np.any(np.diff(pfi) < 0):
        fo = np.argsort(pfi, kind="stable")
        ffi, ftid, fxy = pfi[fo], ptid[fo], axy[fo]
    else:
        ffi, ftid, fxy = pfi, ptid, axy

    def crowd(fi, tid):
        p0 = pos(fi, tid)
        if p0 is None:
            return 0
        a, b = np.searchsorted(ffi, fi), np.searchsorted(ffi, fi, "right")
        d = np.hypot(fxy[a:b, 0] - p0[0], fxy[a:b, 1] - p0[1])
        return sum(1 for t in ftid[a:b][d <= 3.0].tolist() if t != tid and fi in boxes.get(t, ()))

    _empty = set()
    def piece_names(i):
        return pnames_map.get(i, _empty)

    # 3a. Within-piece backfill (#25): once a piece has a confirmed name, fill earlier unnamed frames
    # of that same unbroken piece (never overwriting an existing name, never crossing a teammate swap).
    backfill_within = 0
    backfill_backward = 0
    backfill_events = []
    for i in list(pnames_map):
        fs = visible.get(i)
        if not fs:
            continue
        names = pnames_map[i]
        if len(names) != 1:
            continue
        pc = pieces[i]
        tid = pc["tid"]
        name = next(iter(names))
        if not home_kit(i):
            continue
        if reads.conflict(tid, pc["start"], pc["end"], name):
            continue
        first_idx = next((k for k, f in enumerate(fs) if label_of(drawn.get((f, tid))) == name), None)
        if first_idx is None or first_idx == 0:
            continue
        target = []
        prev = fs[first_idx]
        for k in range(first_idx - 1, -1, -1):
            f = fs[k]
            gap = prev - f
            if gap > 10 or (f, tid) in drawn or name in held.get(f, ()):
                break
            if gap > 4:
                a0, a1 = pos(f, tid), pos(prev, tid)
                if a0 is None or a1 is None or dist_m(a0, a1) > reach(gap):
                    break
                if crossed(tid, f - WINDOW, prev + WINDOW):
                    break
            elif crossed(tid, f - 2, prev + 2):
                break
            target.append(f)
            prev = f
        if target:
            target.reverse()
            n = put(tid, target, name, source=BACKFILL_SOURCE)
            if n:
                backfill_within += n
                backfill_events.append(dict(kind="within_piece", tid=tid, name=name, start=target[0], end=target[-1], frames=n))

    starts = sorted((fs[0], i) for i, fs in visible.items() if len(fs) >= MIN_SAMPLES * 2)
    start_frames = [s for s, _ in starts]

    def has_jump_cut(tid, frame):
        return any(c.get("frame") == frame and c.get("reason") == "jump" for c in cuts.get(tid, ()))

    def tracks_overlap(src, dst, lo, hi):
        bs, bd = boxes.get(src, {}), boxes.get(dst, {})
        for f in range(lo, hi + 1):
            a, b = bs.get(f), bd.get(f)
            if a is not None and b is not None:
                if iou(a, b) >= 0.15:
                    return True
                pa, pb = pos(f, src), pos(f, dst)
                if pa is not None and pb is not None and dist_m(pa, pb) <= 1.0:
                    return True
        return False

    # Losses: a named run that ends with its piece, or drops out for >10 frames inside a piece.
    def losses(only):
        out = []
        for i in only:
            if i not in pnames_map:
                continue
            fs = visible[i]
            tid = pieces[i]["tid"]
            if len(fs) < MIN_SOURCE:
                continue
            named_idx = [k for k, f in enumerate(fs) if label_of(drawn.get((f, tid))) is not None]
            if not named_idx:
                continue
            cand_idx = []
            # Internal dropout > 10 frames after a named frame.
            for k in named_idx:
                if k + 1 < len(fs) and fs[k + 1] - fs[k] > 10:
                    cand_idx.append(k)
            # End of named run: piece end, early stop before a >10-frame dropout, or <=10-frame fading tail.
            last_k = named_idx[-1]
            if last_k == len(fs) - 1 or fs[last_k + 1] - fs[last_k] > 10 or fs[-1] - fs[last_k] <= 10:
                if last_k not in cand_idx:
                    cand_idx.append(last_k)

            for k in cand_idx:
                last = fs[k]
                name = label_of(drawn.get((last, tid)))
                if name is None or name not in sigs:
                    continue
                if any(held.get(f, {}).get(name, tid) != tid for f in range(last + 1, last + MAX_GAP + 1)):
                    continue
                if k == len(fs) - 1 or fs[-1] - last <= 10:
                    later = [f for f in range(last + 1, last + MAX_GAP + 1) if f in boxes[tid]]
                    if any(label_of(drawn.get((f, tid))) == name for f in later):
                        continue
                    # The same track carrying on unnamed is a cut, not a restart, unless it was cut at a crossing or jump.
                    if len(later) > 5 and not (fs[-1] - last <= 10 and k < len(fs) - 1) and not any(
                        (c.get("kind") == "crossing_appearance" or c.get("reason") == "jump")
                        and last <= c.get("frame", -1) <= last + MAX_GAP
                        for c in cuts.get(tid, ())
                    ):
                        continue
                else:
                    # Mid-piece dropout: confirm track actually vanished for >10 frames after last.
                    if any(f in boxes[tid] for f in range(last + 1, last + 11)):
                        continue
                run = [f for f in fs[:k + 1] if label_of(drawn.get((f, tid))) == name]
                if len(run) < MIN_SOURCE or reads.conflict(tid, run[0], last, name):
                    continue
                out.append((last, i, name))
        return sorted(out)

    done = set()
    fresh = list(visible)
    while True:
        L = [x for x in losses(fresh) if (x[1], x[0]) not in done]
        fresh = []
        if not L:
            break
        # Group losses that happen together.
        groups = []
        for x in L:
            for g in groups:
                if any(abs(x[0] - y[0]) <= MAX_GAP and near(pos(x[0], pieces[x[1]]["tid"]), pos(y[0], pieces[y[1]]["tid"]), 6.0) for y in g):
                    g.append(x)
                    break
            else:
                groups.append([x])
        progress = False
        for g in groups:
            for x in g:
                done.add((x[1], x[0]))
            if len({x[2] for x in g}) != len(g):
                continue
            cands = {}
            cand_meta = {}
            for last, i, name in g:
                src = pieces[i]["tid"]
                p0 = pos(last, src)
                if p0 is None:
                    continue
                lo = bisect.bisect_left(start_frames, last - 30)
                hi = bisect.bisect_right(start_frames, last + MAX_GAP)
                for s, j in starts[lo:hi]:
                    dst = pieces[j]["tid"]
                    if j in (y[1] for y in g):
                        continue
                    if dst == src:
                        # Allow same-track continuation only across an immediate jump cut.
                        if not (0 < s - last <= 5 and has_jump_cut(dst, pieces[j]["start"])):
                            continue
                    else:
                        # A restart is a track that appears, not a cut inside a running track.
                        if any(f in boxes[dst] for f in range(s - 10, s)):
                            continue
                    fs_j = visible[j]
                    after = [f for f in fs_j if f > last]
                    if not after or after[0] - last > MAX_GAP:
                        continue
                    # Must have unnamed frames after last and no conflicting name on piece j.
                    pnames = piece_names(j)
                    if not (pnames <= {name}):
                        continue
                    if not any((f, dst) not in drawn for f in after):
                        continue
                    if s < last - 10:
                        if not tracks_overlap(src, dst, max(s, last - 30), last):
                            continue
                    ref_f = s if s >= last else after[0]
                    p1 = pos(ref_f, dst)
                    if p1 is None or dist_m(p0, p1) > reach(ref_f - last):
                        continue
                    cands.setdefault(j, set()).add(i)
                    cand_meta[(i, j)] = after[0]
            cands = {j: s for j, s in cands.items() if home_kit(j)
                     and (visible[j][0], pieces[j]["tid"]) not in corrected}
            if not cands:
                continue
            vec = {}
            for j in cands:
                fs = visible[j]
                # Prefer appearance right at handover if piece j started earlier overlapping src.
                after_starts = [cand_meta[(i, j)] for i in cands[j] if (i, j) in cand_meta]
                a0 = min(after_starts) if after_starts else fs[0]
                v = app.vector(pieces[j]["tid"], a0, a0 + SAMPLE) if a0 > fs[0] else None
                vec[j] = v if v is not None else app.vector(pieces[j]["tid"], fs[0], fs[0] + SAMPLE)
            ref, loc = {}, {}
            for last, i, name in g:
                src = pieces[i]["tid"]
                named = np.asarray([f for f in visible[i] if last - 2 * SAMPLE <= f <= last and label_of(drawn.get((f, src))) == name])
                local = app.vector(src, last - 2 * SAMPLE, last, named)
                loc[i] = local
                sig = sigs[name]
                # The learned signature, adjusted to the light and pose just before the loss.
                if local is not None:
                    ref[i] = np.where(np.isfinite(local) & np.isfinite(sig), 0.5 * (local + sig), np.where(np.isfinite(sig), sig, local))
                else:
                    ref[i] = sig
            if len(g) == 1:
                last, i, name = g[0]
                if crowd(last, pieces[i]["tid"]) >= CROWD:
                    log["rejected"]["restart in a crowd"] += 1
                    continue
                js = sorted(cands)
                if len(js) == 1:
                    j = js[0]
                    d = distance(ref[i], vec[j], amodel)
                    if d > MATCH:
                        log["rejected"]["restart appearance mismatch"] += 1
                        continue
                    pairs = [(g[0], j, d)]
                else:
                    ranked = sorted((distance(ref[i], vec[j], amodel), j) for j in js)
                    if ranked[0][0] > MATCH or ranked[1][0] - ranked[0][0] < 0.3:
                        log["rejected"]["ambiguous restart"] += 1
                        continue
                    pairs = [(g[0], ranked[0][1], ranked[0][0])]
            else:
                js = sorted(cands)
                if len(js) > 4 or len(g) > 4:
                    log["rejected"]["crowded crossing"] += 1
                    continue
                options = []
                for perm in itertools.permutations(js + [None] * len(g), len(g)):
                    chosen = [j for j in perm if j is not None]
                    if len(set(chosen)) != len(chosen) or not chosen:
                        continue
                    cost, ok = 0.0, True
                    for x, j in zip(g, perm):
                        if j is None:
                            cost += 2.0
                            continue
                        if x[1] not in cands[j]:
                            ok = False
                            break
                        d = distance(ref[x[1]], vec[j], amodel)
                        if not math.isfinite(d):
                            ok = False
                            break
                        cost += d
                    if ok:
                        options.append((cost, perm))
                options = sorted(set(options), key=lambda o: (o[0], [(-1 if j is None else j) for j in o[1]]))
                if not options or (len(options) > 1 and options[1][0] - options[0][0] < 0.3):
                    log["rejected"]["ambiguous crossing"] += 1
                    continue
                pairs = [(x, j, distance(ref[x[1]], vec[j], amodel)) for x, j in zip(g, options[0][1]) if j is not None]
            for (last, i, name), j, d in pairs:
                src = pieces[i]["tid"]
                dst = pieces[j]["tid"]
                fs = [f for f in visible[j] if f > last]
                if not fs:
                    continue
                if dst != src and loc[i] is not None and distance(loc[i], vec[j], amodel) > 1.6:
                    log["rejected"]["restart differs from the player before the loss"] += 1
                    continue
                if reads.conflict(dst, fs[0], fs[-1], name):
                    log["rejected"]["restart with conflicting read"] += 1
                    continue
                # End the carry where the receiving track stops looking like this player.
                end = len(fs)
                nxt = fs[0] + SAMPLE
                for k in range(1, len(fs)):
                    if fs[k] - fs[k - 1] > 10:
                        end = k
                        break
                    if fs[k] >= nxt:
                        nxt = fs[k] + SAMPLE
                        v = app.vector(dst, fs[k], fs[k] + SAMPLE)
                        if v is not None and distance(ref[i], v, amodel) > STOP:
                            end = k
                            break
                for k, f in enumerate(fs[:end]):
                    holder = held.get(f, {}).get(name)
                    if holder is not None and holder != dst:
                        # Allow skipping frames where the source track itself flickers back on the same player.
                        if holder == src:
                            pa, pb = pos(f, src), pos(f, dst)
                            if pa is not None and pb is not None and dist_m(pa, pb) <= 1.5:
                                continue
                        end = k
                        break
                n = put(dst, fs[:end], name)
                if n:
                    progress = True
                    fresh.append(j)
                    log["restarts"].append(dict(src=src, dst=dst, name=name, start=fs[0], end=fs[end - 1],
                                                frames=n, distance=round(d, 2), group=len(g)))
        if not progress:
            break

    # 3b. Backward restart handover (#25): when a confirmed named piece starts right where an
    # unnamed same-team piece ended, carry the name backward onto that preceding piece.
    ends = sorted((fs[-1], i) for i, fs in visible.items() if len(fs) >= MIN_SAMPLES * 2)
    end_frames = [e for e, _ in ends]
    for j in list(pnames_map):
        fs_j = visible.get(j)
        if not fs_j or len(fs_j) < MIN_SOURCE:
            continue
        pnames = pnames_map[j]
        if len(pnames) != 1:
            continue
        dst = pieces[j]["tid"]
        name = next(iter(pnames))
        first = fs_j[0]
        if label_of(drawn.get((first, dst))) != name or name not in sigs:
            continue
        # Only backfill from a true piece start (not a cut inside a running track).
        if any(f in boxes[dst] for f in range(first - 10, first)):
            continue
        if any(held.get(f, {}).get(name, dst) != dst for f in range(max(0, first - MAX_GAP), first)):
            continue
        if crowd(first, dst) >= CROWD:
            continue
        if reads.conflict(dst, first, fs_j[-1], name):
            continue
        p1 = pos(first, dst)
        if p1 is None:
            continue
        lo = bisect.bisect_left(end_frames, first - 10)
        hi = bisect.bisect_right(end_frames, first + 10)
        bcands = []
        for e, i in ends[lo:hi]:
            src = pieces[i]["tid"]
            if src == dst or piece_names(i) or not home_kit(i):
                continue
            if (visible[i][-1], src) in corrected:
                continue
            if any(f in boxes[src] for f in range(e + 1, e + 11)):
                continue
            p0 = pos(e, src)
            if p0 is None or dist_m(p0, p1) > reach(first - e):
                continue
            bcands.append((e, i))
        if not bcands:
            continue
        named_j = np.asarray([f for f in fs_j if f <= first + 2 * SAMPLE and label_of(drawn.get((f, dst))) == name])
        vec_dst = app.vector(dst, first, first + 2 * SAMPLE, named_j)
        sig = sigs[name]
        if vec_dst is not None:
            ref_j = np.where(np.isfinite(vec_dst) & np.isfinite(sig), 0.5 * (vec_dst + sig), np.where(np.isfinite(sig), sig, vec_dst))
        else:
            ref_j = sig
        scored = []
        for e, i in bcands:
            src = pieces[i]["tid"]
            v = app.vector(src, e - 2 * SAMPLE, e)
            d = distance(ref_j, v, amodel)
            if math.isfinite(d):
                scored.append((d, e, i, v))
        if not scored:
            continue
        scored.sort(key=lambda x: x[0])
        if scored[0][0] > MATCH:
            continue
        if len(scored) > 1 and scored[1][0] - scored[0][0] < 0.3:
            continue
        d, e, i, v = scored[0]
        src = pieces[i]["tid"]
        if vec_dst is not None and distance(vec_dst, v, amodel) > 1.6:
            continue
        fs_i = [f for f in visible[i] if f < first]
        if not fs_i or reads.conflict(src, fs_i[0], fs_i[-1], name):
            continue
        # Walk backward from the end of piece i until a gap > 10, appearance STOP, or name held.
        target = [fs_i[-1]]
        nxt = fs_i[-1] - SAMPLE
        for k in range(len(fs_i) - 2, -1, -1):
            f = fs_i[k]
            if fs_i[k + 1] - f > 10:
                break
            if name in held.get(f, ()):
                break
            if f <= nxt:
                nxt = f - SAMPLE
                vw = app.vector(src, max(0, f - SAMPLE), f)
                if vw is not None and distance(ref_j, vw, amodel) > STOP:
                    break
            target.append(f)
        target.reverse()
        n = put(src, target, name, source=BACKFILL_SOURCE)
        if n:
            backfill_backward += n
            backfill_events.append(dict(kind="backward_handover", src=src, dst=dst, name=name,
                                        start=target[0], end=target[-1], frames=n, distance=round(d, 2)))

    log["backfill"] = dict(
        within_piece_frames=backfill_within,
        backward_handover_frames=backfill_backward,
        total_added=backfill_within + backfill_backward,
        changed=0,
        events=backfill_events,
    )

    # 3c. Edge re-entry backfill (#26): an unnamed piece that starts at a frame edge after a gap and is
    # followed on the same track by a confirmed name takes that name when the same player left at the
    # same edge within a camera-pan window, the piece looks more like that player than like the track's
    # earlier identity, no read conflicts, and the name is not already drawn in those frames.
    # Find pieces that start after a gap before looking at any labels.
    candidates = []
    for tid, ids in by_tid.items():
        if len(ids) < 2:
            continue
        bx = boxes.get(tid)
        if not bx:
            continue
        for a, b in zip(ids, ids[1:]):
            fa, fb = visible.get(a), visible.get(b)
            if not fa or not fb or fb[0] - fa[-1] > 3:
                continue
            start = fa[0]
            if any(f in bx for f in range(start - GAP_BREAK, start)):
                continue
            # Reuse the piece-name index to skip following pieces without any name.
            if not pnames_map.get(b):
                continue
            candidates.append((tid, ids, a, b, fa, fb))

    edge_reentry_frames = 0
    if candidates:
        size = valid_frame_size(inputs.get("frame_size")) or metadata_frame_size(tracks)
        if size:
            frame_w, frame_h = size
        else:
            # No frame size was supplied: infer it over all tracks, including other teams.
            boxes_all = [t["bbox"] for fr in tracks["frames"] for t in fr["tracks"]]
            frame_w = max(0.0, max(map(itemgetter(2), boxes_all), default=0.0))
            frame_h = max(0.0, max(map(itemgetter(3), boxes_all), default=0.0))
            del boxes_all

    def frame_edges(bb):
        e = set()
        if bb[0] <= EDGE_MARGIN * frame_w:
            e.add("L")
        if bb[2] >= (1 - EDGE_MARGIN) * frame_w:
            e.add("R")
        if bb[1] <= EDGE_MARGIN * frame_h:
            e.add("T")
        if bb[3] >= (1 - EDGE_MARGIN) * frame_h:
            e.add("B")
        return e

    pan_window = int(round(PAN_WINDOW_S * fps))
    exit_index = None
    for tid, ids, a, b, fa, fb in candidates:
        entry = frame_edges(boxes[tid][fa[0]])
        if not entry:
            continue
        fa_labels = [label_of(drawn.get((f, tid))) for f in fa]
        if fa_labels.count(None) < 0.8 * len(fa):
            continue
        lb = Counter(label_of(drawn.get((f, tid))) for f in fb)
        names = [n for n in lb if n is not None]
        if len(names) != 1 or lb[names[0]] < 0.5 * len(fb):
            continue
        name = names[0]
        # Players re-entering at a frame edge can give mixed kit-colour readings. The unnamed
        # piece runs straight into the confirmed piece, so that piece's kit also counts.
        if name not in sigs or not (home_kit(a) or home_kit(b)):
            continue
        start = fa[0]
        if exit_index is None:
            # Index exits once by edge and name, before this step adds any names.
            # Reuse held and limit the scan to each relevant name's preceding pan windows.
            exit_index = defaultdict(list)
            wanted = defaultdict(set)
            for ctid, _, _, cb, cfa, _ in candidates:
                if frame_edges(boxes[ctid][cfa[0]]):
                    window = range(cfa[0] - pan_window, cfa[0])
                    for cn in pnames_map[cb]:
                        wanted[cn].update(window)
            for cn, frames in wanted.items():
                for f in frames:
                    h = held.get(f)
                    if not h:
                        continue
                    xtid = h.get(cn)
                    if xtid is None:
                        continue
                    holders = (xtid,)
                    if f in duplicate_holders:
                        holders += tuple(t for n, t in duplicate_holders[f] if n == cn)
                    for xtid in holders:
                        bx = boxes.get(xtid)
                        if not bx or f not in bx:
                            continue
                        e = frame_edges(bx[f])
                        if e and not any(g in bx for g in range(f + 1, f + GAP_BREAK + 1)):
                            for edge in e:
                                exit_index[(edge, cn)].append((f, xtid))

        exits = [f for edge in entry for f, xtid in exit_index.get((edge, name), ())
                 if xtid != tid and 0 < start - f <= pan_window]
        if not exits:
            log["rejected"]["edge re-entry without a same-name exit at that edge"] += 1
            continue
        if any(name in held.get(f, ()) for f in fa):
            log["rejected"]["edge re-entry name already drawn"] += 1
            continue
        if reads.conflict(tid, fa[0], fa[-1], name):
            log["rejected"]["edge re-entry with conflicting read"] += 1
            continue
        # The track's earlier identity: the nearest earlier named piece on the same track.
        k = ids.index(a)
        earlier = None
        for p in reversed(ids[:k]):
            pn = Counter(label_of(drawn.get((f, tid))) for f in visible.get(p, ()))
            pn.pop(None, None)
            if pn:
                earlier = pn.most_common(1)[0][0]
                break
        if earlier is None or earlier == name or earlier not in sigs:
            log["rejected"]["edge re-entry without an earlier different identity"] += 1
            continue
        v = app.vector(tid, fa[0], fa[-1])
        d_name = distance(v, sigs[name], amodel)
        d_earlier = distance(v, sigs[earlier], amodel)
        if not (math.isfinite(d_name) and d_name < d_earlier):
            log["rejected"]["edge re-entry looks like the earlier identity"] += 1
            continue
        target = [f for f in fa if (f, tid) not in drawn]
        n = put(tid, target, name, source=BACKFILL_SOURCE)
        if n:
            edge_reentry_frames += n
            backfill_events.append(dict(kind="edge_reentry", tid=tid, name=name, earlier=earlier,
                                        start=target[0], end=target[-1], frames=n,
                                        exit=max(exits)))
    log["backfill"]["edge_reentry_frames"] = edge_reentry_frames
    log["backfill"]["total_added"] += edge_reentry_frames

    log["rejected"] = dict(log["rejected"])
    out = dict(D)
    out["drawn"] = drawn
    return out, log


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def dist_m(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def near(a, b, m):
    return a is not None and b is not None and dist_m(a, b) <= m


def roster_numbers(root):
    path = os.path.join(root, "_pipeline", "player_profiles.json")
    with open(path) as f:
        profiles = json.load(f)["tracks"]
    out = {str(v["jersey_number"]) for v in profiles.values() if v.get("player_name") and v.get("jersey_number") is not None}
    extra = os.path.join(root, "_pipeline", "player_profiles_roster_override.json")
    if os.path.exists(extra):
        with open(extra) as f:
            out |= set(json.load(f).get("add", {}))
    return out


def _load_json(p):
    with open(p) as f:
        return json.load(f)


def _load_pickle(p):
    with open(p, "rb") as f:
        return pickle.load(f)


def _stamp(paths):
    return [[os.path.realpath(p), os.path.getsize(p), os.stat(p).st_mtime_ns] for p in paths]


def prepare_cache(bands_path, hair_path, boxes_path, reads_path):
    """Sort the per-game inputs once so each run only reads them."""
    with np.load(bands_path) as z:
        bands, overlap = z["rows"], z["overlap"]
    with np.load(hair_path) as z:
        hair = z["rows"]
    kitrows = Series(bands[:, 0].astype(int), bands[:, 1].astype(int), bands[:, 4:13].astype(float))
    pack = lambda s: (s.fi, s.tid, s.v)
    return dict(stamp=_stamp((bands_path, hair_path, boxes_path, reads_path)), kitrows=pack(kitrows),
                kit=pack(kit_series(bands)), hair=pack(hair_series(hair)), pitch=pitch_index(np.load(boxes_path)),
                overlap=overlap_index(overlap), reads=read_index(_load_pickle(reads_path)))


def load_chain(root, drawn_path, homography):
    """Read the inputs for conservation from the chain run beside a dup3sd_b output."""
    import dup3sd_b_config as dcfg
    run, fname = os.path.split(os.path.abspath(drawn_path))
    if not (fname.startswith("dup3sd_b_") and fname.endswith(".pkl")):
        raise ValueError(f"name conservation needs a dup3sd_b chain output, got {fname}")
    game = fname[len("dup3sd_b_"):-len(".pkl")]
    cfg = dcfg.load_config()
    paths = dcfg.input_paths(cfg, root, game)
    if "hair" not in paths:
        raise ValueError(f"dup3sd_b config has no hair input for {game}")
    kit_cfg = _load_json(os.path.join(run, "name_drop_runtime_config.json"))
    with np.load(homography) as z:
        fps = float(z["fps"])
    inputs = dict(cluster_model=_load_json(kit_cfg["cluster_model"]), roster=roster_numbers(root),
                  keepers=dcfg.keeper_ids(cfg, game), team=kit_cfg.get("required_team", "A"), fps=fps)
    src = (kit_cfg["bands"], paths["hair"], paths["boxes"], paths["reads"])
    cache = paths.get("conservation_cache")
    pre = _load_pickle(cache) if cache and os.path.exists(cache) else None
    if pre is not None and pre["stamp"] == _stamp(src):
        for k in ("kitrows", "kit", "hair"):
            pre[k] = Series(*pre[k], ordered=True)
        inputs["prepared"] = pre
    else:
        with np.load(src[0]) as z:
            inputs["bands"], inputs["overlap"] = z["rows"], z["overlap"]
        with np.load(src[1]) as z:
            inputs["hair"] = z["rows"]
        inputs["pitch"] = np.load(src[2])
        inputs["reads"] = _load_pickle(src[3])
    base = _load_pickle(os.path.join(run, f"{game}_v6_19c_drawn.pkl"))
    return base, _load_json(os.path.join(run, "clean_apply.json")), inputs


def valid_frame_size(size):
    try:
        w, h = size
        w, h = float(w), float(h)
    except (TypeError, ValueError):
        return None
    if math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0:
        return w, h
    return None


def metadata_frame_size(meta):
    """Frame size recorded in a game config or in track metadata."""
    if not isinstance(meta, dict):
        return None
    for size in (meta.get("frame_size"), (meta.get("width"), meta.get("height")),
                 (meta.get("frame_width"), meta.get("frame_height"))):
        valid = valid_frame_size(size)
        if valid:
            return valid
    return None


def video_frame_size(video):
    """Read only the width and height from video metadata; do not decode frames."""
    if not video or not os.path.isfile(video):
        return None
    import struct
    try:
        with open(video, "rb") as f:
            end = f.seek(0, 2)

            def atoms(start, stop):
                pos = start
                while pos + 8 <= stop:
                    f.seek(pos)
                    size, kind = struct.unpack(">I4s", f.read(8))
                    head = 8
                    if size == 1:
                        size = struct.unpack(">Q", f.read(8))[0]
                        head = 16
                    elif size == 0:
                        size = stop - pos
                    if size < head or pos + size > stop:
                        return
                    yield kind, pos + head, pos + size
                    pos += size

            # MP4 and MOV store each track's dimensions in the track header.
            for kind, a, b in atoms(0, end):
                if kind == b"moov":
                    for k, c, d in atoms(a, b):
                        if k == b"trak":
                            for t, e, h in atoms(c, d):
                                if t == b"tkhd" and h - e >= 8:
                                    f.seek(h - 8)
                                    w, ht = struct.unpack(">II", f.read(8))
                                    size = valid_frame_size((w / 65536, ht / 65536))
                                    if size:
                                        return size
    except (OSError, struct.error):
        return None
    try:
        import cv2
    except ImportError:
        return None
    cap = cv2.VideoCapture(str(video))
    try:
        return valid_frame_size((cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()


def pipeline_frame_size(ra, ua, tracks):
    for path in dict.fromkeys(p for p in (getattr(ra, "game_config", None), getattr(ua, "game_config", None)) if p):
        size = metadata_frame_size(_load_json(path))
        if size:
            return size
    return (metadata_frame_size(tracks) or metadata_frame_size(tracks.get("params"))
            or video_frame_size(getattr(ua, "video", None)) or video_frame_size((tracks.get("params") or {}).get("video")))


def apply_from_chain(root, drawn_path, D, tracks, homography, loaded=None, ctx=None, frame_size=None):
    """Run conservation on a dup3sd_b output, reading the chain outputs written beside it."""
    base, kit_report, inputs = loaded or load_chain(root, drawn_path, homography)
    if frame_size is not None:
        inputs = dict(inputs, frame_size=frame_size)
    return conserve(D, base, kit_report, tracks, inputs, ctx=ctx)


def main(argv):
    """name_conservation.py ROOT BANDS HAIR BOXES READS OUT_PKL writes the sorted input cache."""
    root = os.path.abspath(argv[0])
    sys.path.insert(0, root)
    import safe_output as wg
    argv = list(argv)
    wg.begin_run(root, "name_conservation_cache", argv)
    _, bands, hair, boxes, reads, out = argv
    path = wg.out_path(out)
    wg.dump_pickle(prepare_cache(bands, hair, boxes, reads), path, protocol=pickle.HIGHEST_PROTOCOL)
    print(path)


if __name__ == "__main__":
    main(sys.argv[1:])
