"""Split a named span where sock brightness changes, and drop a name its own reads do not support.

Sock and shoe brightness are compared with same-team players on the same frame, so lighting
cancels. Signatures are learned per game and team from confidently named frames. No player,
track or frame is hardcoded.

A named span is cut at a sustained change in relative sock brightness. If the drawn number's
jersey reads fall on only one side of that cut, the other side is unsupported. The name is
dropped on the unsupported side only when its sock-minus-shoe contrast clearly contradicts the
learned signature of that number, and the supported side is closer to that signature.
The drop also needs corroboration: another same-team track overlapping the dropped side whose
sock and shoe signature matches that number clearly better, and which has a confident read of
that number in the same window. Without that corroboration the name is kept.
"""
from __future__ import annotations

import os
import pickle
import statistics
from collections import defaultdict

import numpy as np

CONFIDENT = frozenset(("piece_confirmed", "single_digit_clean"))
STEP = 3
MIN_RUN = 8
WINDOW = 20
SOCK_STEP = 15.0
CONTRAST_GAP = 55.0
CLEAR_MATCH = 12.0
CLEAR_MARGIN = 25.0
READ_CONF = 0.65
SPAN_GAP = 20
MIN_SPAN = 45
SHOE_FILES = {
    "game_b": "issue36_shoe_features_game_b_20261230_204057/game_b_shoe.npz",
    "game_a": "issue36_shoe_features_game_a_20261230_204057/game_a_shoe.npz",
}


def _label(v):
    if v is None:
        return None
    if isinstance(v, tuple):
        return None if v[0] is None else str(v[0])
    return str(v)


def _source(v):
    if isinstance(v, tuple) and len(v) > 1:
        return v[1]
    return None


def _median(vals):
    return float(statistics.median(vals))


def apply(root, game, tracks, D, bands_path):
    """Drop unsupported names after a sustained sock change. Returns a report."""
    game = str(game or "")
    if game.endswith("_umpire"):
        game = game[: -len("_umpire")]
    shoe_rel_path = SHOE_FILES.get(game)
    if not shoe_rel_path:
        raise FileNotFoundError(f"sock/shoe split has no shoe cache for game {game!r}")
    if not bands_path:
        raise FileNotFoundError(f"sock/shoe split has no bands path for game {game!r}")
    shoe_path = os.path.join(root, shoe_rel_path)
    reads_path = os.path.join(root, "v6_9", "work", "digit_reads.pkl")
    run = os.environ.get("FHT_RUN_DIR")
    if run and os.path.isfile(os.path.join(run, "digit_reads.pkl")):
        reads_path = os.path.join(run, "digit_reads.pkl")
    missing = [p for p in (shoe_path, bands_path, reads_path) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError("sock/shoe split missing inputs: " + ", ".join(missing))

    drawn = D["drawn"] if isinstance(D, dict) and "drawn" in D else D
    with np.load(bands_path) as z:
        bands = z["rows"]
    with np.load(shoe_path) as z:
        shoes = z["rows"]
    with open(reads_path, "rb") as f:
        reads = pickle.load(f)

    sock_rows = bands[(bands[:, 3] == 0) & np.isfinite(bands[:, 10])]
    sock = {(int(a), int(b)): float(c) for a, b, c in zip(sock_rows[:, 0], sock_rows[:, 1], sock_rows[:, 10])}
    shoe_rows = shoes[np.isfinite(shoes[:, 2])]
    shoe = {(int(a), int(b)): float(c) for a, b, c in zip(shoe_rows[:, 0], shoe_rows[:, 1], shoe_rows[:, 2])}

    teams = defaultdict(lambda: defaultdict(list))
    team_of = {}
    frames = tracks["frames"] if isinstance(tracks, dict) else tracks
    for fr in frames:
        fi = int(fr["win_frame"])
        for t in fr["tracks"]:
            team = t.get("team")
            team_of[(fi, t["track_id"])] = team
            if team in ("A", "B"):
                teams[team][fi].append(t["track_id"])

    rel_cache = {}

    def rels(fi, tid):
        key = (fi, tid)
        hit = rel_cache.get(key)
        if hit is not None:
            return hit
        out = _rels(fi, tid)
        rel_cache[key] = out
        return out

    def _rels(fi, tid):
        team = team_of.get((fi, tid))
        if team not in ("A", "B"):
            return None, None
        s = h = None
        if (fi, tid) in sock:
            rs = [sock[(fi, o)] for o in teams[team][fi] if o != tid and (fi, o) in sock]
            if len(rs) >= 2:
                s = sock[(fi, tid)] - _median(rs)
        if (fi, tid) in shoe:
            rh = [shoe[(fi, o)] for o in teams[team][fi] if o != tid and (fi, o) in shoe]
            if len(rh) >= 2:
                h = shoe[(fi, tid)] - _median(rh)
        return s, h

    def contrast(tid, lo, hi):
        vals = []
        for f in range(lo, hi + 1):
            if f % STEP:
                continue
            s, h = rels(f, tid)
            if s is not None and h is not None:
                vals.append(s - h)
        if len(vals) < 3:
            return None
        return _median(vals)

    def signature_vec(tid, lo, hi):
        socks, shoes = [], []
        for f in range(lo, hi + 1):
            if f % STEP:
                continue
            s, h = rels(f, tid)
            if s is not None:
                socks.append(s)
            if h is not None:
                shoes.append(h)
        if len(socks) < 3 or len(shoes) < 3:
            return None
        return np.array([_median(socks), _median(shoes)])

    pieces = defaultdict(lambda: defaultdict(list))
    for (fi, tid), v in drawn.items():
        if _source(v) in CONFIDENT and _label(v) is not None:
            pieces[(team_of.get((fi, tid)), _label(v))][tid].append(fi)
    sig = {}
    for key, ts in pieces.items():
        vals = []
        for tid, fs in ts.items():
            c = signature_vec(tid, min(fs), max(fs))
            if c is not None:
                vals.append(c)
        if vals:
            sig[key] = np.median(np.stack(vals), 0)

    reads_by = defaultdict(list)
    for (tid, fi), rs in reads.items():
        for txt, cf in rs:
            if cf >= READ_CONF and str(txt).isdigit():
                reads_by[tid].append((fi, str(txt)))

    def reads_of(tid, n, lo, hi):
        return sum(1 for fi, txt in reads_by.get(tid, ()) if lo <= fi <= hi and txt == n)

    by = defaultdict(list)
    for (fi, tid), v in drawn.items():
        lab = _label(v)
        if lab is not None:
            by[tid].append((fi, lab, _source(v)))

    drops = []
    for tid, rows in by.items():
        rows.sort()
        spans = []
        cur = [rows[0]]
        for row in rows[1:]:
            if row[0] - cur[-1][0] > SPAN_GAP or row[1] != cur[-1][1]:
                spans.append(cur)
                cur = []
            cur.append(row)
        spans.append(cur)
        for cur in spans:
            n = cur[0][1]
            lo, hi = cur[0][0], cur[-1][0]
            if hi - lo < MIN_SPAN:
                continue
            srcs = defaultdict(int)
            for _, _, s in cur:
                srcs[s] += 1
            src = max(srcs, key=srcs.get)
            if src not in CONFIDENT:
                continue
            team = None
            for f, _, _ in cur:
                team = team_of.get((f, tid))
                if team:
                    break
            key = (team, n)
            if key not in sig:
                continue
            ser = []
            for f in range(lo, hi + 1):
                if f % STEP:
                    continue
                s, _ = rels(f, tid)
                if s is not None:
                    ser.append((f, s))
            if len(ser) < 2 * MIN_RUN:
                continue
            best = None
            for i in range(MIN_RUN, len(ser) - MIN_RUN + 1):
                left = _median([v for _, v in ser[max(0, i - WINDOW):i]])
                right = _median([v for _, v in ser[i:min(len(ser), i + WINDOW)]])
                d = abs(right - left)
                if best is None or d > best[0]:
                    best = (d, ser[i][0])
            if best[0] < SOCK_STEP:
                continue
            cut = best[1]
            rb = reads_of(tid, n, lo, cut - 1)
            ra = reads_of(tid, n, cut, hi)
            if (rb > 0 and ra > 0) or (rb == 0 and ra == 0):
                continue
            if rb == 0:
                side, ulo, uhi, slo, shi = "before", lo, cut - 1, cut, hi
            else:
                side, ulo, uhi, slo, shi = "after", cut, hi, lo, cut - 1
            uc = contrast(tid, ulo, uhi)
            sc = contrast(tid, slo, shi)
            if uc is None or sc is None:
                continue
            diff = abs(uc - (sig[key][0] - sig[key][1]))
            sdiff = abs(sc - (sig[key][0] - sig[key][1]))
            if diff < CONTRAST_GAP or sdiff >= diff:
                continue
            own_vec = signature_vec(tid, ulo, uhi)
            if own_vec is None:
                continue
            own_dist = float(np.linalg.norm(own_vec - sig[key]))
            corroboration = None
            seen = set()
            for f in range(ulo, uhi + 1):
                for other in teams.get(team, {}).get(f, ()):
                    if other == tid or other in seen:
                        continue
                    seen.add(other)
                    ov = signature_vec(other, ulo, uhi)
                    if ov is None:
                        continue
                    od = float(np.linalg.norm(ov - sig[key]))
                    if od <= CLEAR_MATCH and own_dist - od >= CLEAR_MARGIN and reads_of(other, n, ulo, uhi) > 0:
                        if corroboration is None or od < corroboration[1]:
                            corroboration = (other, od)
            if corroboration is None:
                continue
            cleared = 0
            for f in range(ulo, uhi + 1):
                v = drawn.get((f, tid))
                if _label(v) == n:
                    drawn[(f, tid)] = None
                    cleared += 1
            drops.append(dict(tid=int(tid), name=n, team=team, span=[int(lo), int(hi)], cut=int(cut),
                              side=side, dropped=[int(ulo), int(uhi)], frames=cleared,
                              contrast_gap=round(diff, 1), supported_gap=round(sdiff, 1),
                              reads=[rb, ra], source=src,
                              corroborating_track=int(corroboration[0]),
                              corroborating_distance=round(corroboration[1], 1),
                              own_distance=round(own_dist, 1)))

    if drops:
        drop_at = defaultdict(set)
        for d in drops:
            for f in range(d["dropped"][0], d["dropped"][1] + 1):
                drop_at[f].add((d["tid"], d["name"]))
        for fr in frames:
            fi = int(fr["win_frame"])
            wanted = drop_at.get(fi)
            if not wanted:
                continue
            for t in fr["tracks"]:
                rp = t.get("roster_profile") or {}
                shown = None
                if t.get("roster_confirmed") and rp.get("jersey_number") is not None:
                    shown = str(rp["jersey_number"])
                elif t.get("confirmed_jersey") is not None:
                    shown = str(t["confirmed_jersey"])
                if shown is None:
                    continue
                if (t["track_id"], shown) in wanted:
                    t["roster_confirmed"] = False
                    t["confirmed_jersey"] = None
                    t["roster_profile"] = None
                    t["drawn_name_source"] = "sock_shoe_split_dropped"

    return dict(applied=True, drops=drops, signatures={f"{k[0]}:{k[1]}": [round(float(v[0]), 2), round(float(v[1]), 2)] for k, v in sig.items()})

