"""Rescue pass for unnamed Tam boxes and soft lineup role prior (#8).

Two general mechanisms run after name conservation, rules, umpire kit, and kit-team restore:
1. Agreeing-reads rescue pass: rescues unnamed home-kit Team A runs that already have agreeing
   jersey reads (strong two-digit reads, weak two-digit reads confirmed by #1 per-game appearance
   signature, or strong single-digit reads with zero two-digit conflicts and appearance agreement,
   preventing 14->4 confusions). Unnamed runs are split at teammate crossings (IoU >= 0.12) and
   propagation is bounded around the agreeing reads so mixed tracks are never contaminated.
2. Soft starting-XI / lineup role prior: learns each outfield player's soft pitch-zone distribution
   from confidently named frames (optionally seeded from roster/lineup roles) and names unnamed
   home-kit tracks at opening centre passes and low-speed restarts ONLY when both per-game
   appearance signature (hair, socks, height, kit) and role position agree with a clear margin.
   Never names on position alone.

Invariants:
- Goalkeepers (e.g. Sierra Duncan #9 in varsity_home_roster.json) are excluded from all outfield
  naming candidates.
- Existing drawn names are never overwritten.
- A Tam name is never drawn more than once in the same frame.
- No hardcoded players, track IDs, times, or colours.
"""
import json
import math
import os
import pickle
from collections import Counter, defaultdict

import numpy as np

import dup3sd_b_config as dcfg
import name_conservation as nc

MIN_CONF = 0.30
MIN_READ_CONF = 0.55
TWO_DIGIT_HI_CONF = 0.75
SINGLE_DIGIT_HI_CONF = 0.80
CROSSING_IOU = 0.12
RUN_MAX_GAP = 10
MIN_RUN_FRAMES = 5
READ_REACH_FRAMES = 75
ROLE_MIN_RUN_FRAMES = 15
ROLE_OPENING_END_FRAME = 450
ROLE_RESTART_MAX_DISP_YD = 3.0
ROLE_RESTART_MIN_TEAM_A = 5
ROLE_MAX_APP_DIST = 1.15
ROLE_MIN_APP_MARGIN = 0.35
ROLE_MAX_POS_SIGMA = 1.0
MAX_CLASH_FRAC = 0.15


def load_goalkeeper_numbers(root):
    """Return jersey numbers of goalkeepers from varsity_home_roster.json (never outfield candidates)."""
    path = os.path.join(root, "_pipeline", "varsity_home_roster.json")
    if not os.path.isfile(path):
        return set()
    with open(path, encoding="utf-8") as f:
        roster = json.load(f)
    return {
        str(g["jersey"])
        for g in roster.get("goalkeepers", [])
        if g.get("jersey") is not None and str(g["jersey"]).strip() != ""
    }


def load_raw_reads(root, drawn_path):
    """Load unfiltered digit reads indexed by track_id -> sorted list of (frame, number, conf)."""
    fname = os.path.basename(os.path.abspath(drawn_path))
    if not (fname.startswith("dup3sd_b_") and fname.endswith(".pkl")):
        return {}
    game = fname[len("dup3sd_b_"):-len(".pkl")]
    cfg = dcfg.load_config()
    paths = dcfg.input_paths(cfg, root, game)
    reads_path = paths.get("reads")
    if not reads_path or not os.path.isfile(reads_path):
        return {}
    with open(reads_path, "rb") as f:
        raw = pickle.load(f)
    by_tid = defaultdict(list)
    for (tid, fi), lst in raw.items():
        for num, conf in lst:
            c = float(conf)
            if c >= MIN_READ_CONF:
                by_tid[int(tid)].append((int(fi), str(num), c))
    for tid in by_tid:
        by_tid[tid].sort()
    return dict(by_tid)


def load_homography(homography_path):
    if not homography_path or not os.path.isfile(homography_path):
        return None
    with np.load(homography_path) as z:
        if "H_img_to_pitch_yd" in z:
            return np.array(z["H_img_to_pitch_yd"], copy=True)
    return None


def load_extra(root, drawn_path, homography_path, shared_homography=False):
    """Load extra inputs (raw reads + homography + GK exclusions) for background preloading."""
    return {
        "raw_reads": load_raw_reads(root, drawn_path),
        "H": None if shared_homography else load_homography(homography_path),
        "gk_numbers": load_goalkeeper_numbers(root),
    }


def _projection(H):
    """Project foot points, caching each frame's homography as Python numbers."""
    cache = {}
    if H is None or not isinstance(H, np.ndarray) or H.dtype != np.float64:
        return lambda fi, bbox: _img_to_pitch(H, fi, bbox)
    length = len(H)

    def project(fi, bbox):
        if fi < 0 or fi >= length:
            return None
        if fi in cache:
            h = cache[fi]
        else:
            raw = H[fi]
            h = None if np.isnan(raw).any() else tuple(map(float, raw.ravel()))
            cache[fi] = h
        if h is None:
            return None
        x = 0.5 * (bbox[0] + bbox[2])
        y = bbox[3]
        z = h[6] * x + h[7] * y + h[8]
        if abs(z) < 1e-9:
            return None
        return (
            float((h[0] * x + h[1] * y + h[2]) / z),
            float((h[3] * x + h[4] * y + h[5]) / z),
        )
    return project


def _img_to_pitch(H, fi, bbox):
    if H is None or fi < 0 or fi >= len(H):
        return None
    h = H[fi]
    if np.isnan(h).any():
        return None
    x = 0.5 * (bbox[0] + bbox[2])
    y = bbox[3]
    z = h[2, 0] * x + h[2, 1] * y + h[2, 2]
    if abs(z) < 1e-9:
        return None
    return (
        float((h[0, 0] * x + h[0, 1] * y + h[0, 2]) / z),
        float((h[1, 0] * x + h[1, 1] * y + h[1, 2]) / z),
    )


def _small_median(values):
    if any(not math.isfinite(v) for v in values):
        return float(np.median(values))
    v = sorted(values)
    n = len(v)
    mid = n // 2
    return float(v[mid]) if n % 2 else float((v[mid - 1] + v[mid]) / 2)


def _split_runs(flist, drawn, tid, crossing_set=None):
    runs = []
    cur = []
    get = drawn.get
    cross = crossing_set or ()
    for fi in flist:
        if get((fi, tid)) is not None or (cross and fi in cross):
            if cur:
                runs.append(cur)
                cur = []
        else:
            if cur and fi - cur[-1] > RUN_MAX_GAP:
                runs.append(cur)
                cur = []
            cur.append(fi)
    if cur:
        runs.append(cur)
    return runs


def _learn_role_prior(D_base, boxes_by_tid, H, gk_numbers, project=None):
    """Learn soft per-player pitch-zone distribution (med_x, med_y, std_x, std_y) from confident frames."""
    if H is None:
        return {}
    pos_by_player = defaultdict(list)
    confident = frozenset(nc.CONFIDENT)
    project = project or _projection(H)
    for (fi, tid), v in D_base.items():
        if v is None or (fi % 15) != 0:
            continue
        if nc.source_of(v) not in confident:
            continue
        nm = nc.label_of(v)
        if nm is None or nm in gk_numbers:
            continue
        bb = boxes_by_tid.get(tid, {}).get(fi)
        if bb is not None:
            pt = project(fi, bb)
            if pt is not None:
                pos_by_player[nm].append(pt)
    prior = {}
    for nm, pts in pos_by_player.items():
        if len(pts) >= 5:
            arr = np.asarray(pts, dtype=np.float64)
            prior[nm] = (
                float(np.median(arr[:, 0])),
                float(np.median(arr[:, 1])),
                max(10.0, float(np.std(arr[:, 0]))),
                max(8.0, float(np.std(arr[:, 1]))),
            )
    return prior


def rescue_and_role_prior(D, D_base, tracks, inputs, extra, nc_ctx=None, shared=None):
    wrapped = isinstance(D, dict) and "drawn" in D
    D_map = D["drawn"] if wrapped else D
    D_base = D_base["drawn"] if isinstance(D_base, dict) and "drawn" in D_base else D_base
    """Apply agreeing-reads rescue pass and soft lineup role prior in place on a copy of D."""
    gk_numbers = set(extra.get("gk_numbers") or ())
    raw_reads = extra.get("raw_reads") or {}
    H = extra.get("H")

    req_team = inputs.get("team", "A")
    cmodel = inputs["cluster_model"]
    roster = set(inputs.get("roster") or ()) - gk_numbers
    two_digit = {n for n in roster if len(n) == 2}
    single_digit = {n for n in roster if len(n) == 1}

    pre = inputs.get("prepared")
    if pre is not None:
        kitrows = pre["kitrows"]
        hair = pre["hair"]
        kit = pre["kit"]
    else:
        bands = inputs["bands"]
        kitrows = nc.Series(bands[:, 0].astype(int), bands[:, 1].astype(int), bands[:, 4:13].astype(float))
        hair = nc.hair_series(inputs["hair"])
        kit = nc.kit_series(bands)

    boxes_by_tid = defaultdict(dict)
    t_frames = defaultdict(list)
    team_a_by_frame = {}
    read_tids = set(raw_reads.keys())
    crossing_frames = {}
    all_boxes = []
    unowned_frames = {}
    iou = nc.iou
    get_drawn = D_map.get
    collect = shared is not None
    if collect:
        track_fis, track_ts, frame_map = defaultdict(list), defaultdict(list), {}
        shared.update(team=req_team, track_fis=track_fis, track_ts=track_ts, frame_map=frame_map)
    for f in tracks["frames"]:
        fi = f["win_frame"]
        active = [t for t in f["tracks"]
                  if t.get("team") == req_team and not t.get("staff") and t.get("conf", 1.0) >= MIN_CONF]
        if collect:
            frame_map[fi] = f["tracks"]
        if not active:
            continue
        ta = []
        has_unnamed_read = False
        for t in active:
            tid, bb = t["track_id"], t["bbox"]
            ta.append((tid, bb))
            if collect:
                track_fis[tid].append(fi)
                track_ts[tid].append(t)
            fm = boxes_by_tid.get(tid)
            if fm is None:
                fm = boxes_by_tid[tid] = {}
                fl = t_frames[tid] = []
            else:
                fl = t_frames[tid]
            fm[fi] = bb
            fl.append(fi)
            if not has_unnamed_read and tid in read_tids and get_drawn((fi, tid)) is None:
                has_unnamed_read = True
        team_a_by_frame[fi] = ta
        all_boxes.append((fi, [(t["track_id"], t["bbox"], t.get("team"), bool(t.get("interpolated")), bool(t.get("staff"))) for t in f["tracks"]]))
        if has_unnamed_read and len(ta) >= 2:
            # Sort a copy by left edge so boxes that cannot overlap are never compared.
            ordered = sorted(ta, key=lambda x: x[1][0])
            n = len(ordered)
            for i in range(n):
                t1, b1 = ordered[i]
                right = b1[2]
                for j in range(i + 1, n):
                    t2, b2 = ordered[j]
                    if b2[0] >= right:
                        break
                    if b2[2] > b1[0] and b1[3] > b2[1] and b2[3] > b1[1]:
                        if iou(b1, b2) >= CROSSING_IOU:
                            for tt in (t1, t2):
                                cs = crossing_frames.get(tt)
                                if cs is None:
                                    crossing_frames[tt] = cs = set()
                                cs.add(fi)

    # A crossing with any player, either team, can put another player's shirt
    # inside this track's box. An interpolated box is not a detection of this
    # player, so when it overlaps a real detection at the existing crossing IoU
    # the real detection owns the visible shirt. Reads on that interpolated box
    # are credited to the owner, and the frame splits the unnamed run so a
    # rescued name cannot spread across the crossing.
    real_overlaps = {}
    for fi, boxes in all_boxes:
        interps = [b for b in boxes if b[3] and not b[4]]
        if not interps:
            continue
        reals = [b for b in boxes if not b[3] and not b[4]]
        for tid, bb, team, interp, staff in interps:
            for otid, ob, oteam, ointerp, ostaff in reals:
                if ob[0] >= bb[2] or bb[0] >= ob[2] or ob[1] >= bb[3] or bb[1] >= ob[3]:
                    continue
                ov = iou(bb, ob)
                if ov < CROSSING_IOU:
                    continue
                real_overlaps.setdefault((fi, tid), []).append((ov, otid, oteam))
                unowned_frames.setdefault(tid, set()).add(fi)

    boxes_at = {fi: boxes for fi, boxes in all_boxes}
    moved = defaultdict(list)
    filtered = {}
    for tid, rows in raw_reads.items():
        kept = []
        for fi, num, conf in rows:
            overs = real_overlaps.get((fi, tid))
            if not overs:
                kept.append((fi, num, conf))
                continue
            overs = sorted(overs, reverse=True)
            owner_tid, owner_team = overs[0][1], overs[0][2]
            if owner_team == req_team:
                moved[owner_tid].append((fi, num, conf))
        filtered[tid] = kept
    for owner_tid, rows in moved.items():
        have = {(fi, num) for fi, num, conf in filtered.get(owner_tid, [])}
        dest = filtered.setdefault(owner_tid, [])
        for row in rows:
            if (row[0], row[1]) not in have:
                dest.append(row)
                have.add((row[0], row[1]))
        dest.sort()
    raw_reads = filtered
    read_tids = set(raw_reads.keys())

    if nc_ctx and nc_ctx.get('app') is not None and nc_ctx.get('sigs') is not None:
        app, sigs, model = nc_ctx['app'], nc_ctx['sigs'], nc_ctx['model']
    else:
        app = nc.Appearance(hair, kit, boxes_by_tid, kitrows)
        pieces, piece_of = [], {}
        for tid, flist in t_frames.items():
            idx = len(pieces)
            pieces.append({"tid": tid, "frames": flist})
            for fi in flist:
                piece_of[(tid, fi)] = idx
        sigs, model = nc.learn_signatures(app, D_base, piece_of, pieces)
    sigs = {k: v for k, v in sigs.items() if k not in gk_numbers}
    project = _projection(H)
    role_prior = _learn_role_prior(D_base, boxes_by_tid, H, gk_numbers, project)

    kit_cache = {}

    def is_home_kit(tid, lo, hi):
        key = (tid, lo, hi)
        if key not in kit_cache:
            kit_cache[key] = home_kit_uncached(tid, lo, hi)
        return kit_cache[key]

    kit_models = []
    for part_name, offset in (("shirt", 0), ("sock", 3)):
        if part_name == "shirt" or part_name in cmodel:
            part = cmodel[part_name]
            mu, sd, centres = (np.asarray(part[k], float) for k in ("mu", "sd", "centres"))
            teams = np.array(part["team"])
            kit_models.append((offset, mu.tolist(), sd.tolist(), [c.tolist() for c in centres], teams.tolist(), part))

    def nearest_team(values, model):
        offset, mu, sd, centres, teams, part = model
        v = values[offset:offset + 3]
        if any(math.isnan(float(x)) for x in v):
            return None
        z0 = (float(v[0]) - mu[0]) / sd[0]
        z1 = (float(v[1]) - mu[1]) / sd[1]
        z2 = (float(v[2]) - mu[2]) / sd[2]
        best = None
        best_d = None
        for c, team in zip(centres, teams):
            d = (z0 - c[0]) ** 2 + (z1 - c[1]) ** 2 + (z2 - c[2]) ** 2
            if best_d is None or d < best_d:
                best, best_d = team, d
        # Ties and unusual values use the original classifier.
        if best is None or not math.isfinite(best_d):
            return nc.team_labels(np.asarray(v, float), part)[0]
        return best

    kit_columns = [0, 1, 2, 6, 7, 8]

    def home_kit_uncached(tid, lo, hi):
        r, _ = kitrows.rows(tid, lo, hi)
        if len(r) < 3:
            return False
        # Only shirt and sock samples are needed for this check.
        med = nc.nanmedian(r[:, kit_columns]).tolist()
        for model in kit_models:
            if nearest_team(med, model) != req_team:
                return False
        return True

    D_out = dict(D_map)
    used_in_frame = defaultdict(set)
    for (fi, _tid), v in D_out.items():
        if v is not None:
            if type(v) is tuple and type(v[0]) is str:
                nm = v[0]
            else:
                nm = nc.label_of(v)
            used = used_in_frame.get(fi)
            if used is None:
                used_in_frame[fi] = {nm}
            else:
                used.add(nm)

    counts = Counter()
    rescued_runs = []

    changed_tids = set()

    def commit(tid, apply_frames, chosen, source_tag):
        if chosen in gk_numbers:
            return 0
        free_frames = [fi for fi in apply_frames if D_out.get((fi, tid)) is None and chosen not in used_in_frame[fi]]
        if not apply_frames or len(free_frames) < (1.0 - MAX_CLASH_FRAC) * len(apply_frames):
            return 0
        changed_tids.add(tid)
        for fi in free_frames:
            D_out[(fi, tid)] = (chosen, source_tag)
            used_in_frame[fi].add(chosen)
        counts[source_tag] += len(free_frames)
        rescued_runs.append((tid, apply_frames[0], apply_frames[-1], chosen, source_tag, len(free_frames)))
        return len(free_frames)

    unnamed_runs = {tid: _split_runs(flist, D_out, tid) for tid, flist in t_frames.items()}

    # Pass 1: Agreeing-reads rescue on crossing-split unnamed home-kit runs.
    for tid, flist in t_frames.items():
        rs = raw_reads.get(tid)
        if not rs:
            continue
        runs = unnamed_runs[tid]
        cross = set(crossing_frames.get(tid) or ())
        cross.update(unowned_frames.get(tid) or ())
        if cross:
            split = []
            for original in runs:
                if cross.isdisjoint(original):
                    split.append(original)
                    continue
                cur = []
                for fi in original:
                    if fi in cross:
                        if cur:
                            split.append(cur)
                            cur = []
                    else:
                        cur.append(fi)
                if cur:
                    split.append(cur)
            runs = split
        for run in runs:
            if len(run) < MIN_RUN_FRAMES:
                continue
            lo, hi = run[0], run[-1]
            run_rs = [(fi, num, conf) for fi, num, conf in rs if lo <= fi <= hi]
            if not run_rs or not is_home_kit(tid, lo, hi):
                continue

            td_hi, td_all, sd_hi, sd_all = Counter(), Counter(), Counter(), Counter()
            read_frames = []
            for fi, num, conf in run_rs:
                if num in two_digit:
                    td_all[num] += 1
                    if conf >= TWO_DIGIT_HI_CONF:
                        td_hi[num] += 1
                    read_frames.append((fi, num))
                elif num in single_digit:
                    sd_all[num] += 1
                    if conf >= SINGLE_DIGIT_HI_CONF:
                        sd_hi[num] += 1
                    read_frames.append((fi, num))

            chosen, source_tag, rfs = None, None, None

            # 1A: Strong two-digit agreeing reads
            if td_hi:
                best_n, best_hi = td_hi.most_common(1)[0]
                tot_td = sum(td_all.values())
                second_td = td_all.most_common(2)[1][1] if len(td_all) >= 2 else 0
                partial = sum(sd_all[d] for d in set(best_n) if d in sd_all)
                if (
                    (best_hi >= 3 or (best_hi >= 2 and (td_all[best_n] >= 3 or partial >= 2)))
                    and td_all[best_n] >= 0.70 * tot_td
                    and second_td <= 1
                ):
                    chosen = best_n
                    source_tag = "rescue_td_strong"
                    rfs = [fi for fi, nm in read_frames if nm == best_n or nm in set(best_n)]

            # 1B: Weak two-digit reads (+ partial digit support) + #1 appearance signature agreement
            if chosen is None and td_hi:
                best_n, best_hi = td_hi.most_common(1)[0]
                best_all = td_all[best_n]
                tot_td = sum(td_all.values())
                second_td = td_all.most_common(2)[1][1] if len(td_all) >= 2 else 0
                partial = sum(sd_all[d] for d in set(best_n) if d in sd_all)
                if (
                    best_hi >= 1
                    and (best_all >= 2 or partial >= 1)
                    and best_all >= 0.65 * tot_td
                    and second_td <= 1
                    and best_n in sigs
                ):
                    vec = app.vector(tid, lo, hi)
                    if vec is not None:
                        dists = sorted((nc.distance(vec, sv, model), nm) for nm, sv in sigs.items())
                        rank = next((i for i, (_, nm) in enumerate(dists) if nm == best_n), 99)
                        d_best = dists[rank][0] if rank < len(dists) else math.inf
                        if rank == 0 and d_best <= 1.25:
                            chosen = best_n
                            source_tag = "rescue_td_app"
                            rfs = [fi for fi, nm in read_frames if nm == best_n or nm in set(best_n)]

            # 1C: Strong single-digit reads (must have learned signature, zero 2-digit reads, never 14->4)
            if chosen is None and sd_hi and not td_hi:
                best_d, best_hi = sd_hi.most_common(1)[0]
                tot_sd = sum(sd_all.values())
                has_super = any(best_d in n for n in td_all)
                if (
                    best_d in sigs
                    and not has_super
                    and best_hi >= 5
                    and sd_all[best_d] >= 0.75 * tot_sd
                    and sum(td_all.values()) == 0
                ):
                    vec = app.vector(tid, lo, hi)
                    ok_app = False
                    if vec is not None:
                        d_self = nc.distance(vec, sigs[best_d], model)
                        ok_app = d_self <= 1.50
                        if ok_app:
                            for sup in two_digit:
                                if best_d in sup and sup in sigs:
                                    if nc.distance(vec, sigs[sup], model) < d_self - 0.10:
                                        ok_app = False
                                        break
                    if ok_app:
                        chosen = best_d
                        source_tag = "rescue_sd_strong"
                        rfs = [fi for fi, nm in read_frames if nm == best_d]

            if chosen is not None and rfs:
                rlo, rhi = min(rfs) - READ_REACH_FRAMES, max(rfs) + READ_REACH_FRAMES
                apply_frames = [fi for fi in run if rlo <= fi <= rhi]
                commit(tid, apply_frames, chosen, source_tag)

    # Keep a rescued name that the track already supports with independent
    # reads of the same number, taken from frames where no other player
    # overlaps it. The crossing split above still decides names on its own
    # pieces, so a name that appears only because of that split stays. This
    # only fills frames those pieces left unnamed, and only when the same
    # unnamed run, split at teammate crossings but not at the crossing, meets
    # the existing rescue support rules using the reads that are not in doubt.
    def split_at(runs, cross):
        if not cross:
            return runs
        split = []
        for original in runs:
            if cross.isdisjoint(original):
                split.append(original)
                continue
            cur = []
            for fi in original:
                if fi in cross:
                    if cur:
                        split.append(cur)
                        cur = []
                else:
                    cur.append(fi)
            if cur:
                split.append(cur)
        return split

    def choose_from_reads(tid, run, rs):
        lo, hi = run[0], run[-1]
        run_rs = [(fi, num, conf) for fi, num, conf in rs if lo <= fi <= hi]
        if not run_rs or not is_home_kit(tid, lo, hi):
            return None, None, None
        td_hi, td_all, sd_hi, sd_all = Counter(), Counter(), Counter(), Counter()
        read_frames = []
        for fi, num, conf in run_rs:
            if num in two_digit:
                td_all[num] += 1
                if conf >= TWO_DIGIT_HI_CONF:
                    td_hi[num] += 1
                read_frames.append((fi, num))
            elif num in single_digit:
                sd_all[num] += 1
                if conf >= SINGLE_DIGIT_HI_CONF:
                    sd_hi[num] += 1
                read_frames.append((fi, num))
        chosen, source_tag, rfs = None, None, None
        if td_hi:
            best_n, best_hi = td_hi.most_common(1)[0]
            tot_td = sum(td_all.values())
            second_td = td_all.most_common(2)[1][1] if len(td_all) >= 2 else 0
            partial = sum(sd_all[d] for d in set(best_n) if d in sd_all)
            if (
                (best_hi >= 3 or (best_hi >= 2 and (td_all[best_n] >= 3 or partial >= 2)))
                and td_all[best_n] >= 0.70 * tot_td
                and second_td <= 1
            ):
                chosen = best_n
                source_tag = "rescue_td_strong"
                rfs = [fi for fi, nm in read_frames if nm == best_n or nm in set(best_n)]
        if chosen is None and td_hi:
            best_n, best_hi = td_hi.most_common(1)[0]
            best_all = td_all[best_n]
            tot_td = sum(td_all.values())
            second_td = td_all.most_common(2)[1][1] if len(td_all) >= 2 else 0
            partial = sum(sd_all[d] for d in set(best_n) if d in sd_all)
            if (
                best_hi >= 1
                and (best_all >= 2 or partial >= 1)
                and best_all >= 0.65 * tot_td
                and second_td <= 1
                and best_n in sigs
            ):
                vec = app.vector(tid, lo, hi)
                if vec is not None:
                    dists = sorted((nc.distance(vec, sv, model), nm) for nm, sv in sigs.items())
                    rank = next((i for i, (_, nm) in enumerate(dists) if nm == best_n), 99)
                    d_best = dists[rank][0] if rank < len(dists) else math.inf
                    if rank == 0 and d_best <= 1.25:
                        chosen = best_n
                        source_tag = "rescue_td_app"
                        rfs = [fi for fi, nm in read_frames if nm == best_n or nm in set(best_n)]
        if chosen is None and sd_hi and not td_hi:
            best_d, best_hi = sd_hi.most_common(1)[0]
            tot_sd = sum(sd_all.values())
            has_super = any(best_d in n for n in td_all)
            if (
                best_d in sigs
                and not has_super
                and best_hi >= 5
                and sd_all[best_d] >= 0.75 * tot_sd
                and sum(td_all.values()) == 0
            ):
                vec = app.vector(tid, lo, hi)
                ok_app = False
                if vec is not None:
                    d_self = nc.distance(vec, sigs[best_d], model)
                    ok_app = d_self <= 1.50
                    if ok_app:
                        for sup in two_digit:
                            if best_d in sup and sup in sigs:
                                if nc.distance(vec, sigs[sup], model) < d_self - 0.10:
                                    ok_app = False
                                    break
                if ok_app:
                    chosen = best_d
                    source_tag = "rescue_sd_strong"
                    rfs = [fi for fi, nm in read_frames if nm == best_d]
        return chosen, source_tag, rfs

    for tid, flist in t_frames.items():
        rs = raw_reads.get(tid)
        if not rs or tid not in unowned_frames:
            continue
        runs = split_at(unnamed_runs[tid], crossing_frames.get(tid) or ())
        for run in runs:
            if len(run) < MIN_RUN_FRAMES:
                continue
            if not any(D_out.get((fi, tid)) is None for fi in run):
                continue
            chosen, source_tag, rfs = choose_from_reads(tid, run, rs)
            if chosen is None or not rfs:
                continue
            independent = []
            for fi, num, conf in rs:
                if num != chosen or not (run[0] <= fi <= run[-1]):
                    continue
                boxes = boxes_at.get(fi)
                if not boxes:
                    continue
                me = next((b for b in boxes if b[0] == tid), None)
                if me is None:
                    continue
                overlapped = False
                for otid, ob, oteam, ointerp, ostaff in boxes:
                    if otid == tid or ostaff or oteam == "umpire":
                        continue
                    if ob[0] >= me[1][2] or me[1][0] >= ob[2] or ob[1] >= me[1][3] or me[1][1] >= ob[3]:
                        continue
                    if iou(me[1], ob) >= CROSSING_IOU:
                        overlapped = True
                        break
                if not overlapped:
                    independent.append(fi)
            if not independent:
                continue
            rlo, rhi = min(rfs) - READ_REACH_FRAMES, max(rfs) + READ_REACH_FRAMES
            apply_frames = [fi for fi in run if rlo <= fi <= rhi and D_out.get((fi, tid)) is None]
            if apply_frames:
                commit(tid, apply_frames, chosen, source_tag)

    # Pass 2: Soft starting-XI / lineup role prior at opening centre passes and low-speed restarts.
    # Stationary teammates at a centre pass may have mild box overlap without crossing, so do not
    # split opening/restart runs on static IoU; still break on frame gaps and already-named frames.
    if role_prior and sigs:
        role_proposals = []
        for tid, flist in t_frames.items():
            rs = raw_reads.get(tid, ())
            runs = _split_runs(flist, D_out, tid) if tid in changed_tids else unnamed_runs[tid]
            for run in runs:
                if len(run) < ROLE_MIN_RUN_FRAMES:
                    continue
                lo, hi = run[0], run[-1]
                is_opening = lo <= ROLE_OPENING_END_FRAME
                if not is_opening and len(team_a_by_frame[lo]) < ROLE_RESTART_MIN_TEAM_A:
                    continue
                pts = [project(fi, boxes_by_tid[tid][fi]) for fi in run[:30:5]]
                pts = [p for p in pts if p is not None]
                if len(pts) < 2:
                    continue
                disp = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
                if not (is_opening or disp < ROLE_RESTART_MAX_DISP_YD):
                    continue
                if not is_home_kit(tid, lo, hi):
                    continue
                if any(num in two_digit and conf >= TWO_DIGIT_HI_CONF for fi, num, conf in rs if lo <= fi <= hi):
                    continue
                vec = app.vector(tid, lo, min(hi, lo + 60))
                if vec is None:
                    continue
                px = _small_median([p[0] for p in pts])
                py = _small_median([p[1] for p in pts])
                cands = []
                run_used = Counter()
                for fi in run:
                    used = used_in_frame.get(fi)
                    if used:
                        run_used.update(used)
                for nm, sv in sigs.items():
                    if nm not in role_prior:
                        continue
                    if run_used.get(nm, 0) > 0.10 * len(run):
                        continue
                    d_app = nc.distance(vec, sv, model)
                    mx, my, sx, sy = role_prior[nm]
                    d_pos = math.hypot((px - mx) / sx, (py - my) / sy)
                    cands.append((d_app, d_pos, nm))
                cands.sort()
                if len(cands) >= 2:
                    d1, p1, nm1 = cands[0]
                    d2, _, _ = cands[1]
                    if d1 <= ROLE_MAX_APP_DIST and (d2 - d1) >= ROLE_MIN_APP_MARGIN and p1 <= ROLE_MAX_POS_SIGMA:
                        apply_frames = [fi for fi in run if fi <= lo + 90]
                        role_proposals.append((d1 + 0.25 * p1, tid, apply_frames, nm1))
        # Commit best-scoring role-prior matches first so stronger matches win once-per-frame.
        role_proposals.sort(key=lambda x: x[0])
        for _score, tid, apply_frames, nm1 in role_proposals:
            commit(tid, apply_frames, nm1, "rescue_role_prior")

    report = {
        "gk_excluded": sorted(gk_numbers),
        "learned_signatures": sorted(sigs.keys()),
        "role_prior_players": sorted(role_prior.keys()),
        "rescued_runs": len(rescued_runs),
        "rescued_frames": sum(counts.values()),
        "by_source": dict(counts),
    }
    if wrapped:
        out = dict(D); out["drawn"] = D_out; return out, report
    return D_out, report
