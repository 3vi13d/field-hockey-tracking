"""Name conservation after the naming chain.

A named Tam player does not vanish from the pitch. This stage restores names in two places:
- continuity: a name that stops on a continuous track only because of a kit-colour reading,
  with no overlapping player and no confident conflicting read;
- restarts and crossings: a named track that ends and an unnamed Tam track that starts within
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


def conserve(D, base, kit_report, tracks, inputs):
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
    for (fi, tid), v in drawn.items():
        if v is not None:
            held[fi][label_of(v)] = tid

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

    def home_kit(p):
        if p not in kit_cache:
            pc = pieces[p]
            r, _ = kitrows.rows(pc["tid"], pc["start"], pc["end"])
            ok = False
            if len(r):
                m = nanmedian(r)
                ok = team_labels(m[0:3], model["shirt"])[0] == team and team_labels(m[6:9], model["sock"])[0] == team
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

    def put(tid, frames, name):
        n = 0
        for fi in frames:
            key = (fi, tid)
            if key in drawn or fi not in boxes.get(tid, ()) or name in held[fi]:
                continue
            drawn[key] = (name, SOURCE)
            held[fi][name] = tid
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

    # 3. Restarts and crossings.
    app = Appearance(pre["hair"], None, boxes, pre["kit"]) if pre else Appearance(inputs["hair"], bands, boxes)
    sigs, amodel = learn_signatures(app, D["drawn"], piece_of, pieces)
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

    starts = sorted((fs[0], i) for i, fs in visible.items() if len(fs) >= MIN_SAMPLES * 2)
    start_frames = [s for s, _ in starts]

    def piece_names(i):
        tid = pieces[i]["tid"]
        return {label_of(drawn.get((f, tid))) for f in pieces[i]["frames"]} - {None}

    # Losses: a named run that ends with its piece.
    def losses(only):
        out = []
        for i in only:
            fs = visible[i]
            tid = pieces[i]["tid"]
            name = label_of(drawn.get((fs[-1], tid)))
            if name is None:
                continue
            last = fs[-1]
            if name not in sigs or len(fs) < MIN_SOURCE:
                continue
            if any(held.get(f, {}).get(name, tid) != tid for f in range(last + 1, last + MAX_GAP + 1)):
                continue
            later = [f for f in range(last + 1, last + MAX_GAP + 1) if f in boxes[tid]]
            if any(label_of(drawn.get((f, tid))) == name for f in later):
                continue
            # The same track carrying on unnamed is a cut, not a restart, unless it was cut at a crossing.
            if len(later) > 5 and not any(c.get("kind") == "crossing_appearance" and last <= c.get("frame", -1) <= last + MAX_GAP
                                          for c in cuts.get(tid, ())):
                continue
            run = [f for f in fs if label_of(drawn.get((f, tid))) == name]
            if len(run) < MIN_SOURCE or reads.conflict(tid, run[0], last, name):
                continue
            out.append((last, i, name))
        return sorted(out)

    done = set()
    fresh = list(visible)
    for _ in range(3):
        L = [x for x in losses(fresh) if x[1] not in done]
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
                done.add(x[1])
            if len({x[2] for x in g}) != len(g):
                continue
            cands = {}
            for last, i, name in g:
                src = pieces[i]["tid"]
                p0 = pos(last, src)
                if p0 is None:
                    continue
                lo = bisect.bisect_left(start_frames, last - 10)
                hi = bisect.bisect_right(start_frames, last + MAX_GAP)
                for s, j in starts[lo:hi]:
                    dst = pieces[j]["tid"]
                    if dst == src or j in (y[1] for y in g):
                        continue
                    # A restart is a track that appears, not a cut inside a running track.
                    if any(f in boxes[dst] for f in range(s - 10, s)):
                        continue
                    p1 = pos(s, dst)
                    if p1 is None or dist_m(p0, p1) > reach(s - last):
                        continue
                    cands.setdefault(j, set()).add(i)
            cands = {j: s for j, s in cands.items() if not piece_names(j) and home_kit(j)
                     and (visible[j][0], pieces[j]["tid"]) not in corrected}
            if not cands:
                continue
            vec = {}
            for j in cands:
                fs = visible[j]
                vec[j] = app.vector(pieces[j]["tid"], fs[0], fs[0] + SAMPLE)
            ref, loc = {}, {}
            for last, i, name in g:
                src = pieces[i]["tid"]
                named = np.asarray([f for f in visible[i] if f >= last - 2 * SAMPLE and label_of(drawn.get((f, src))) == name])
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
                dst = pieces[j]["tid"]
                fs = [f for f in visible[j] if f > last]
                if not fs:
                    continue
                if loc[i] is not None and distance(loc[i], vec[j], amodel) > 1.6:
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
                    if name in held.get(f, ()):
                        end = k
                        break
                n = put(dst, fs[:end], name)
                if n:
                    progress = True
                    fresh.append(j)
                    log["restarts"].append(dict(src=pieces[i]["tid"], dst=dst, name=name, start=fs[0], end=fs[end - 1],
                                                frames=n, distance=round(d, 2), group=len(g)))
        if not progress:
            break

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


def apply_from_chain(root, drawn_path, D, tracks, homography, loaded=None):
    """Run conservation on a dup3sd_b output, reading the chain outputs written beside it."""
    base, kit_report, inputs = loaded or load_chain(root, drawn_path, homography)
    return conserve(D, base, kit_report, tracks, inputs)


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
