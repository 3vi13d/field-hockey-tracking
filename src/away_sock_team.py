"""Move shadowed away-kit boxes off team A, one box at a time.

The early kit split uses shirt brightness, so a white away shirt in shadow can be
called team A and then given a Tam name. Brightness is not used here.

Each game learns the home and away shirt and sock colours from its stored band
samples (team A is the home side). A team A box moves to team B only when:
- the away socks are a distinct learned colour from the home socks, and
- the shirt is not home-blue (shirt a* is not closer to the learned home shirt), and
- the socks match the learned away sock colour, and
- the socks are not the learned home sock colour (blue socks stay A).

The decision is per box, so a mixed track keeps any blue-shirt or blue-sock stretch.
A Tam name on a box that moves to B is removed. Other boxes on the track keep their names.
Umpires, goalkeepers and staff are left alone.
"""
import numpy as np

MIN_SOCK_A_SEPARATION = 6.0
SOCK_A_FRACTION = 0.25
SOCK_B_BLUE_FRACTION = 0.15
MIN_SAMPLES = 20


def learn_kit_colours(rows):
    """Median shirt a* and sock (a*, b*) of each side, from stored band rows."""
    rows = np.asarray(rows, float)
    if rows.ndim != 2 or rows.shape[1] < 13 or len(rows) == 0:
        return None
    clean = rows[:, 3] == 0 if rows.shape[1] > 3 else np.ones(len(rows), bool)
    out = {}
    for team, flag in (("A", 0.0), ("B", 1.0)):
        m = clean & (rows[:, 2] == flag) & np.isfinite(rows[:, 5]) & np.isfinite(rows[:, 11]) & np.isfinite(rows[:, 12])
        if int(m.sum()) < MIN_SAMPLES:
            return None
        out[team] = dict(
            shirt_a=float(np.median(rows[m][:, 5])),
            sock=np.median(rows[m][:, 11:13], axis=0),
        )
    return out


def away_socks_are_distinct(kit):
    if kit is None:
        return False
    return float(kit["B"]["sock"][0] - kit["A"]["sock"][0]) >= MIN_SOCK_A_SEPARATION


def shirt_is_home_blue(shirt_a, kit):
    home = kit["A"]["shirt_a"]
    away = kit["B"]["shirt_a"]
    return abs(float(shirt_a) - home) < abs(float(shirt_a) - away)


def socks_are_home(sock_ab, kit):
    """Home socks, including blue socks. A blue sock stays team A."""
    sock = np.asarray(sock_ab, float)
    home = np.asarray(kit["A"]["sock"], float)
    away = np.asarray(kit["B"]["sock"], float)
    blue_cut = home[1] + SOCK_B_BLUE_FRACTION * (away[1] - home[1])
    closer_home = abs(float(sock[1]) - home[1]) <= abs(float(sock[1]) - away[1])
    return bool(float(sock[1]) <= blue_cut and closer_home)


def socks_match_away(sock_ab, kit):
    sock = np.asarray(sock_ab, float)
    home_a = float(kit["A"]["sock"][0])
    away_a = float(kit["B"]["sock"][0])
    threshold = home_a + SOCK_A_FRACTION * (away_a - home_a)
    if float(sock[0]) < threshold:
        return False
    return not socks_are_home(sock, kit)


def box_moves_to_away(team, role, shirt, sock, kit):
    if team != "A" or kit is None or not away_socks_are_distinct(kit):
        return False
    if role in ("umpire", "gk", "other", "staff"):
        return False
    if shirt is None or sock is None:
        return False
    shirt = np.asarray(shirt, float)
    sock = np.asarray(sock, float)
    if shirt.size < 3 or sock.size < 3 or not np.isfinite(shirt[:3]).all() or not np.isfinite(sock[:3]).all():
        return False
    sock_ab = sock[1:3]
    if shirt_is_home_blue(shirt[1], kit):
        return False
    if socks_are_home(sock_ab, kit):
        return False
    return socks_match_away(sock_ab, kit)


def _index(rows):
    out = {}
    for r in rows:
        out[(int(r[0]), int(r[1]))] = r
    return out


def _role(t):
    if t.get("staff"):
        return "staff"
    team = t.get("team")
    if team in ("umpire", "gk"):
        return team
    return team


def _clear_name(t):
    changed = False
    if t.get("roster_profile") is not None:
        t["roster_profile"] = None
        changed = True
    if t.get("roster_confirmed"):
        t["roster_confirmed"] = False
        changed = True
    if t.get("name"):
        t["name"] = None
        changed = True
    return changed


def _drawn_named(v):
    return isinstance(v, tuple) and v and v[0] not in (None, "") and str(v[0]) not in ("A", "B")



MIN_STRETCH_BOXES = 8
MIN_AWAY_SHARE = 0.60
GAP_FRAMES = 15
SHIRT_AWAY_FRACTION = 0.35
LOWER_HOME_B = -20.0
LOWER_HOME_A = 8.0


def shirt_clearly_not_home(shirt_a, kit):
    """Shirt a* is clearly on the away side, not merely not home-blue."""
    home = float(kit["A"]["shirt_a"])
    away = float(kit["B"]["shirt_a"])
    return float(shirt_a) <= away + SHIRT_AWAY_FRACTION * (home - away)


def lower_shirt_is_home(mid, kit):
    """Lower shirt still blue is clear home evidence, even if the sock band is contaminated."""
    if mid is None:
        return False
    mid = np.asarray(mid, float)
    if mid.size < 3 or not np.isfinite(mid[:3]).all():
        return False
    return bool(mid[2] <= LOWER_HOME_B and mid[1] >= LOWER_HOME_A)


def sample_quality_ok(row):
    if row is None:
        return False
    if row.shape[0] > 3 and row[3] == 1:
        return False
    return bool(np.isfinite(row[4:7]).all() and np.isfinite(row[10:13]).all())


def classify_sample(row, kit):
    """Return 'away', 'home', or 'weak' for one stored band row."""
    if not sample_quality_ok(row):
        return "weak"
    shirt = row[4:7]
    sock = row[10:13]
    mid = row[7:10]
    if socks_are_home(sock[1:3], kit) or lower_shirt_is_home(mid, kit) or shirt_is_home_blue(shirt[1], kit):
        return "home"
    if shirt_clearly_not_home(shirt[1], kit) and socks_match_away(sock[1:3], kit):
        return "away"
    return "weak"


def away_stretches(samples, min_boxes=MIN_STRETCH_BOXES):
    """Contiguous away stretches. samples: list of (frame, label) in frame order.

    A time gap or clear home evidence breaks a stretch. A stretch is kept only
    when it has at least min_boxes clear away samples and clear away readings
    are most of its sampled frames.
    """
    kept = []
    segments = []
    cur = []
    prev = None
    for fi, label in samples:
        if prev is not None and fi - prev > GAP_FRAMES:
            if cur:
                segments.append(cur)
            cur = []
        cur.append((fi, label))
        prev = fi
    if cur:
        segments.append(cur)
    for seg in segments:
        pieces = []
        piece = []
        for fi, label in seg:
            if label == "home":
                if piece:
                    pieces.append(piece)
                    piece = []
            else:
                piece.append((fi, label))
        if piece:
            pieces.append(piece)
        for piece in pieces:
            away_n = sum(1 for _, lab in piece if lab == "away")
            sampled = sum(1 for _, lab in piece if lab in ("away", "weak"))
            if away_n < min_boxes:
                continue
            if sampled and away_n / sampled < MIN_AWAY_SHARE:
                continue
            kept.append((piece[0][0], piece[-1][0]))
    return kept


def _in_stretch(fi, stretches):
    return any(a <= fi <= b for a, b in stretches)


def _classified_index(rows, kit):
    """Classify stored band rows together and index tracks with enough away samples.

    Only tracks with at least MIN_STRETCH_BOXES away samples are indexed.
    The last row for a frame and track wins, as in _index.
    """
    arr = np.asarray(rows, dtype=float)
    if not len(arr):
        return {}, set()
    finite = np.isfinite(arr[:, 4:7]).all(axis=1) & np.isfinite(arr[:, 10:13]).all(axis=1)
    quality = (arr[:, 3] != 1) & finite

    shirt_a = arr[:, 5]
    sock_a = arr[:, 11]
    sock_b = arr[:, 12]
    home_shirt = kit["A"]["shirt_a"]
    away_shirt = kit["B"]["shirt_a"]
    home_sock = np.asarray(kit["A"]["sock"], float)
    away_sock = np.asarray(kit["B"]["sock"], float)

    blue_cut = home_sock[1] + SOCK_B_BLUE_FRACTION * (away_sock[1] - home_sock[1])
    home_socks = (sock_b <= blue_cut) & (np.abs(sock_b - home_sock[1]) <= np.abs(sock_b - away_sock[1]))
    lower_home = (np.isfinite(arr[:, 7:10]).all(axis=1)
                  & (arr[:, 9] <= LOWER_HOME_B) & (arr[:, 8] >= LOWER_HOME_A))
    home = home_socks | lower_home | (np.abs(shirt_a - home_shirt) < np.abs(shirt_a - away_shirt))
    away = ((shirt_a <= away_shirt + SHIRT_AWAY_FRACTION * (float(home_shirt) - float(away_shirt)))
            & (sock_a >= float(home_sock[0]) + SOCK_A_FRACTION * (float(away_sock[0]) - float(home_sock[0])))
            & ~home_socks)
    # 0 = weak, 1 = home, 2 = away
    labels = np.zeros(len(arr), dtype=np.int8)
    labels[quality & home] = 1
    labels[quality & ~home & away] = 2

    # Restrict all work to tracks that could possibly reach the minimum away length.
    away_tracks, counts = np.unique(arr[labels == 2, 1].astype(np.int64), return_counts=True)
    candidate = set(away_tracks[counts >= MIN_STRETCH_BOXES].tolist())
    if not candidate:
        return {}, set()

    tracks = arr[:, 1].astype(np.int64)
    mask = np.isin(tracks, np.fromiter(candidate, dtype=np.int64, count=len(candidate)))
    selected = np.flatnonzero(mask)
    frames = arr[selected, 0].astype(np.int64).tolist()
    tids = tracks[selected].tolist()
    labs = labels[selected].tolist()
    # Keep weak entries here so a later weak duplicate replaces an earlier sample.
    names = ("weak", "home", "away")
    index = dict(zip(zip(frames, tids), map(names.__getitem__, labs)))
    return index, candidate


def apply(T, D, rows, kit=None):
    """Move matching team A boxes to team B and drop their Tam names. Returns a report."""
    if kit is None:
        kit = learn_kit_colours(rows)
    report = dict(moved_boxes=0, cleared_names=0, tracks=[], applied=bool(kit and away_socks_are_distinct(kit)))
    if not report["applied"]:
        return report
    index, candidate = _classified_index(rows, kit)
    drawn = D.get("drawn") if isinstance(D, dict) else None
    if not candidate:
        return report
    tracks = set()
    by_track = {}
    for f in T["frames"]:
        fi = f["win_frame"]
        for t in f["tracks"]:
            tid = t["track_id"]
            if tid in candidate:
                items = by_track.get(tid)
                if items is None:
                    by_track[tid] = [(fi, t)]
                else:
                    items.append((fi, t))

    get = index.get
    moved = set()
    for tid, items in by_track.items():
        items.sort(key=lambda x: x[0])
        samples = []
        for fi, t in items:
            if t.get("team") != "A" or t.get("staff"):
                samples.append((fi, "home"))
            else:
                samples.append((fi, get((fi, tid), "weak")))
        kept = away_stretches(samples)
        if not kept:
            continue
        k = 0
        for (fi, t), (_, label) in zip(items, samples):
            while k < len(kept) and kept[k][1] < fi:
                k += 1
            if k == len(kept):
                break
            if kept[k][0] <= fi and label != "home":
                moved.add(id(t))

    # Hysteresis: a short return to team A between away stretches, or a short
    # weak tail after an away stretch, stays team B. Clear home evidence and
    # long gaps still end the away stretch, so a blue stretch stays team A.
    hold_frames = 45
    tail_frames = 30
    for tid, items in by_track.items():
        items.sort(key=lambda x: x[0])
        n = len(items)
        dem = [id(t) in moved for _, t in items]
        if not any(dem):
            continue
        changed = True
        while changed:
            changed = False
            i = 0
            while i < n:
                if not dem[i]:
                    i += 1
                    continue
                j = i
                while j < n and dem[j]:
                    j += 1
                k = j
                while k < n and not dem[k]:
                    k += 1
                if k < n and k > j:
                    gap = items[k][0] - items[j - 1][0]
                    ok = gap <= hold_frames and all(
                        items[p][1].get("team") == "A" and not items[p][1].get("staff")
                        for p in range(j, k)
                    )
                    if ok:
                        for p in range(j, k):
                            dem[p] = True
                            moved.add(id(items[p][1]))
                        changed = True
                i = j
        # Short weak tail after the last demoted box, only if it does not hit home evidence.
        last = max(i for i in range(n) if dem[i])
        for k in range(last + 1, n):
            fi, t = items[k]
            if t.get("team") != "A" or t.get("staff"):
                break
            if fi - items[last][0] > tail_frames:
                break
            if get((fi, tid), "weak") == "home":
                break
            dem[k] = True
            moved.add(id(t))
        first = min(i for i in range(n) if dem[i])
        for k in range(first - 1, -1, -1):
            fi, t = items[k]
            if t.get("team") != "A" or t.get("staff"):
                break
            if items[first][0] - fi > tail_frames:
                break
            if get((fi, tid), "weak") == "home":
                break
            dem[k] = True
            moved.add(id(t))

        # A short team B run that is entered from team A and returns to team A
        # within a short gap is not a steady away stretch. Leave it team A so
        # the track does not flip away and straight back. A short B run at the
        # start of a track, with no team A before it, is left alone.
        short_b_frames = 24
        return_frames = 30
        i = 0
        while i < n:
            if not dem[i]:
                i += 1
                continue
            j = i
            while j < n and dem[j]:
                j += 1
            prev_a = i > 0 and items[i - 1][1].get("team") == "A" and not items[i - 1][1].get("staff")
            next_a = (
                j < n
                and items[j][1].get("team") == "A"
                and not items[j][1].get("staff")
                and items[j][0] - items[j - 1][0] <= return_frames
            )
            span = items[j - 1][0] - items[i][0]
            if prev_a and next_a and span <= short_b_frames:
                for p in range(i, j):
                    dem[p] = False
                    moved.discard(id(items[p][1]))
            i = j

    for f in T["frames"]:
        fi = f["win_frame"]
        for t in f["tracks"]:
            tid = t["track_id"]
            if tid not in candidate or id(t) not in moved:
                continue
            if t.get("team") != "A" or t.get("staff"):
                continue
            t["team"] = "B"
            t["away_sock_demoted"] = True
            report["moved_boxes"] += 1
            tracks.add(int(tid))
            if _clear_name(t):
                report["cleared_names"] += 1
            if drawn is not None and _drawn_named(drawn.get((fi, tid))):
                drawn[(fi, tid)] = None
                report["cleared_names"] += 1
    report["tracks"] = sorted(tracks)
    return report


def violations(T, D, rows):
    """Boxes inside a kept away stretch that are still team A or still named."""
    kit = learn_kit_colours(rows)
    bad = []
    if kit is None or not away_socks_are_distinct(kit):
        return bad
    index = _index(rows)
    drawn = D.get("drawn") if isinstance(D, dict) else {}
    by_track = {}
    for f in T["frames"]:
        fi = f["win_frame"]
        for t in f["tracks"]:
            by_track.setdefault(t["track_id"], []).append((fi, t))
    stretches_of = {}
    for tid, items in by_track.items():
        items.sort(key=lambda x: x[0])
        samples = [(fi, classify_sample(index.get((fi, tid)), kit)) for fi, t in items]
        stretches_of[tid] = away_stretches(samples)
    for f in T["frames"]:
        fi = f["win_frame"]
        for t in f["tracks"]:
            if t.get("staff") or t.get("team") in ("umpire", "gk"):
                continue
            tid = t["track_id"]
            if not _in_stretch(fi, stretches_of.get(tid, [])):
                continue
            if classify_sample(index.get((fi, tid)), kit) == "home":
                continue
            named = bool(t.get("roster_profile")) or _drawn_named(drawn.get((fi, tid)))
            if t.get("team") == "A" or named:
                bad.append((fi, int(tid), t.get("team"), named))
    return bad
