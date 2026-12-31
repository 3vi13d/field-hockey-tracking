"""Permanent Del Norte Q2 regression cases, scored next to Ed's 18 MC Q1 (Marin Catholic) corrections.

Cases live in configs/dn_regression_cases.json (a copy is written to each regression run folder).
Each case has one or more checks. A check names a frame range, the track ids (plus a reference
pitch position used only when none of those ids is present, so a renumbered track is still found),
and the expected drawn number and/or team.

Check kinds:
- expect_number: the box must be drawn with that number on at least min_share of the frames where
  the player is present, on every drawn box on that player. With include_duplicates, an overlapping
  duplicate box on the same player is checked too, so an unnamed duplicate box counts as a fail.
- forbid_number: the box must not be drawn with that number.
- expect_team: the box team must be that team ("A" Tam, "B" opponent, "umpire" official).
- forbid_teams: the box team must not be one of these.
- expect_named_one_of: the box must be drawn with one of these numbers (used when the exact number
  is not yet confirmed).
- not_drawn_ok: for umpire, coach and other non-player checks, a frame where the box is not drawn
  (below the 0.30 cutoff or marked staff) counts as right, because it is not drawn as a team player.
- reference_boxes: per-frame source boxes locate the player even if track ids change. Used with
  expect_number, forbid_numbers or forbid_double_digit for single-digit and confusion cases.
- max_gk_drawn (frame-level): at most this many GK boxes drawn in the frame, and with
  gk_near_goal_yd every drawn GK box must be within that many yards of a goal line.

Version 2: a frame where the player's box is hidden by the rules layer because the player is off
the pitch counts as right instead of as a missing name. This applies to every case.

A check is pass, partial (some frames right, below min_share) or fail. A case passes only when
every check passes, fails when no check has any right frame, and is partial otherwise. The trade-off compares each version with a baseline version and lists the
cases it gained, lost, improved or worsened.

Read-only: this module never writes. The command line writes only into a new run folder through
the safe_output write guard.

Usage (from an analysis root, or with --dn-root and --mc-root):
  python src/dn_regression_cases.py --version v6.16d=DRAWN.pkl:TRACKS.json [--version ...]
      [--baseline v6.16d] [--cases configs/dn_regression_cases.json] [--mc-corrections]
"""
import argparse
import json
import os
import pickle
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CASES = os.path.join(HERE, "..", "configs", "dn_regression_cases.json")
PITCH_RADIUS_YD = 2.0
RANK = {"pass": 2, "partial": 1, "fail": 0, "absent": -1}


def load_cases(path=None):
    with open(path or DEFAULT_CASES) as f:
        return json.load(f)


def label_of(v):
    if v is None:
        return None
    return str(v[0] if isinstance(v, (tuple, list)) else v)


def index_tracks(tracks_json):
    """win_frame -> {track_id: track}"""
    return {f["win_frame"]: {t["track_id"]: t for t in f["tracks"]} for f in tracks_json["frames"]}


MIN_CONF = 0.30  # renderer draw-confidence cutoff: boxes below this are not drawn
DUP_IOU = 0.25   # a same-side box overlapping the player's box at least this much is a duplicate box


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / ua if ua > 0 else 0.0


def is_drawn(t):
    """The renderer draws a box only at conf >= 0.30 and never draws a staff box."""
    return t.get("conf", 1) >= MIN_CONF and not t.get("staff")


OFF_PITCH = "off pitch"  # rules_reason written by the rules layer


def off_pitch_hidden(t):
    """A box the rules layer hid because the player is off the pitch, which would otherwise be drawn."""
    return bool(t.get("staff")) and t.get("rules_reason") == OFF_PITCH and t.get("conf_before_staff", 0) >= MIN_CONF


def find_boxes(frames_idx, pitch, fi, check):
    """Drawn boxes on the player for this check at frame fi.

    The player is found by the listed track ids when any is present, otherwise by the nearest box
    to the reference pitch position (within PITCH_RADIUS_YD, same side when side is given).
    With include_duplicates, every other drawn box on the same side that overlaps the player's box
    (IoU >= DUP_IOU) is added, so an unnamed duplicate box counts. Boxes under the draw-confidence
    cutoff are not drawn and are ignored."""
    row = frames_idx.get(fi, {})
    found = [row[t] for t in check.get("track_ids", []) if t in row and is_drawn(row[t])]
    if not found and pitch and check.get("pitch"):
        ref = check["pitch"]
        best, best_d = None, PITCH_RADIUS_YD
        for tid, t in row.items():
            p = pitch.get((fi, tid))
            if p is None or not is_drawn(t):
                continue
            if check.get("side") and t.get("team") not in (check["side"], "gk"):
                continue
            dd = ((p[0] - ref[0]) ** 2 + (p[1] - ref[1]) ** 2) ** 0.5
            if dd <= best_d:
                best, best_d = t, dd
        if best is not None:
            found = [best]
    if found and check.get("include_duplicates"):
        ids = {b["track_id"] for b in found}
        for tid, t in row.items():
            if tid in ids or not is_drawn(t):
                continue
            if any(t.get("team") == b.get("team") and iou(t["bbox"], b["bbox"]) >= DUP_IOU for b in found):
                found.append(t)
                ids.add(tid)
    return found


GOAL_LINES_YD = (0.0, 91.4)


def score_frame_check(check, case, frames_idx, pitch=None):
    """Frame-level check: at most max_gk_drawn GK boxes drawn in the frame, and every drawn GK box
    within gk_near_goal_yd of a goal line (pitch x)."""
    f0, f1 = check.get("frames") or case["frames"]
    n = ok = 0
    counts = Counter()
    far = 0
    for fi in range(f0, f1 + 1):
        row = frames_idx.get(fi)
        if row is None:
            continue
        n += 1
        gks = [t for t in row.values() if t.get("team") == "gk" and is_drawn(t)]
        counts[len(gks)] += 1
        good = len(gks) <= check.get("max_gk_drawn", 1)
        if pitch and "gk_near_goal_yd" in check:
            for t in gks:
                p = pitch.get((fi, t["track_id"]))
                if p is not None and min(abs(p[0] - g) for g in GOAL_LINES_YD) > check["gk_near_goal_yd"]:
                    good = False
                    far += 1
        ok += bool(good)
    share = ok / n if n else 0.0
    need = check.get("min_share", 0.8)
    status = "absent" if n == 0 else ("pass" if share >= need else ("partial" if ok else "fail"))
    return dict(id=check["id"], status=status, frames_present=n, frames_ok=ok, share=round(share, 3),
                gk_boxes_per_frame=dict(counts), gk_boxes_far_from_goal=far)


def score_located_check(check, case, drawn, frames_idx):
    """Score the player at saved per-frame boxes, independent of track renumbering.

    Every frame must show the expected label for a positive check; one forbidden label fails a
    negative check. A window with no drawn player at all is absent, never a silent pass."""
    f0, f1 = check.get("frames") or case["frames"]
    refs = check["reference_boxes"]
    positive = "expect_number" in check
    forbidden = {str(v) for v in check.get("forbid_numbers", [])}
    n = ok = present = 0
    seen = Counter()
    teams = Counter()
    for fi in range(f0, f1 + 1):
        ref = refs.get(str(fi))
        if ref is None:
            raise ValueError(f"{case['id']}/{check['id']}: no reference box for frame {fi}")
        candidates = [(iou(ref, t["bbox"]), t) for t in frames_idx.get(fi, {}).values() if is_drawn(t)]
        candidates.sort(key=lambda x: x[0], reverse=True)
        boxes = [t for overlap, t in candidates if overlap >= 0.5]
        if boxes:
            present += 1
        elif any(off_pitch_hidden(t) and iou(ref, t["bbox"]) >= 0.5 for t in frames_idx.get(fi, {}).values()):
            present += 1
            n += 1
            ok += 1
            teams["off pitch"] += 1
            continue
        elif not positive:
            continue
        n += 1
        labels = []
        for b in boxes:
            l = label_of(drawn.get((fi, b["track_id"]))) if b.get("team") == "A" else None
            if l is not None:
                m = re.match(r"^#?([0-9]+)(?:\s+.+)?$", l)
                if m:
                    l = m.group(1)
            labels.append(l)
            seen[l if l is not None else "unnamed"] += 1
            teams[str(b.get("team"))] += 1
        if positive:
            good = bool(boxes) and all(l == str(check["expect_number"]) for l in labels)
        else:
            good = all(l not in forbidden and not (
                check.get("forbid_double_digit") and l is not None and l.isdigit() and len(l) >= 2
            ) for l in labels)
        ok += bool(good)
    share = ok / n if n else 0.0
    if not present:
        status = "absent"
    elif share >= check.get("min_share", 1.0):
        status = "pass"
    elif ok:
        status = "partial"
    else:
        status = "fail"
    return dict(id=check["id"], status=status, frames_present=present, frames_scored=n, frames_ok=ok,
                share=round(share, 3), drawn=dict(seen), teams=dict(teams))


BALL_CTX = None


def set_ball(ball, H, valid):
    global BALL_CTX
    BALL_CTX = dict(ball=ball, H=H, valid=valid) if ball is not None else None


def _ball_mod():
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import ball_regression
    return ball_regression


def score_check(check, case, drawn, frames_idx, pitch=None):
    if "forbid_ball_pitch" in check:
        return _ball_mod().score_ball_check(check, case, BALL_CTX)
    if "reference_boxes" in check:
        return score_located_check(check, case, drawn, frames_idx)
    if "max_gk_drawn" in check:
        return score_frame_check(check, case, frames_idx, pitch)
    f0, f1 = check.get("frames") or case["frames"]
    n = 0
    ok = 0
    seen = Counter()
    teams = Counter()
    for fi in range(f0, f1 + 1):
        boxes = find_boxes(frames_idx, pitch, fi, check)
        if not boxes:
            row = frames_idx.get(fi, {})
            if not check.get("not_drawn_ok") and any(t in row and off_pitch_hidden(row[t]) for t in check.get("track_ids", [])):
                n += 1
                ok += 1
                teams["off pitch"] += 1
                continue
            if check.get("not_drawn_ok"):
                row = frames_idx.get(fi, {})
                if any(t in row for t in check.get("track_ids", [])):
                    n += 1
                    ok += 1
                    teams["not drawn"] += 1
            continue
        n += 1
        labels = [label_of(drawn.get((fi, b["track_id"]))) for b in boxes]
        # a Tam name is only drawn on a team A box
        labels = [l if b.get("team") == "A" else None for l, b in zip(labels, boxes)]
        bteams = [b.get("team") for b in boxes]
        for l in labels:
            seen[l if l is not None else "unnamed"] += 1
        for t in bteams:
            teams[str(t)] += 1
        good = True
        if "expect_number" in check:
            want = str(check["expect_number"])
            good = good and all(l == want for l in labels)
        if "expect_named_one_of" in check:
            allowed = {str(v) for v in check["expect_named_one_of"]}
            good = good and all(l in allowed for l in labels)
        if "forbid_number" in check:
            bad = str(check["forbid_number"])
            good = good and all(l != bad for l in labels)
        if "expect_team" in check:
            good = good and all(t == check["expect_team"] for t in bteams)
        if "forbid_teams" in check:
            good = good and all(t not in check["forbid_teams"] for t in bteams)
        ok += bool(good)
    share = ok / n if n else 0.0
    need = check.get("min_share", 0.8)
    if n == 0:
        status = "absent"
    elif share >= need:
        status = "pass"
    elif ok > 0:
        status = "partial"
    else:
        status = "fail"
    return dict(id=check["id"], status=status, frames_present=n, frames_ok=ok, share=round(share, 3),
                drawn=dict(seen), teams=dict(teams))


def score_cases(cases, drawn, frames_idx, pitch=None):
    out = []
    for case in cases["cases"]:
        if case.get("status") == "superseded":
            continue
        checks = [score_check(c, case, drawn, frames_idx, pitch) for c in case["checks"]]
        statuses = [c["status"] for c in checks]
        if all(s == "pass" for s in statuses):
            status = "pass"
        elif all(s in ("fail", "absent") for s in statuses):
            status = "fail" if "fail" in statuses else "absent"
        else:
            status = "partial"
        row = dict(id=case["id"], moment=case.get("moment"), status=status, checks=checks)
        if case.get("to_confirm"):
            row["to_confirm"] = True
        out.append(row)
    return out


def trade_off(results_by_version, baseline):
    """For each version, cases gained, lost, improved or worsened against the baseline."""
    base = {r["id"]: r["status"] for r in results_by_version[baseline]}
    out = {}
    for ver, rows in results_by_version.items():
        gained, lost, improved, worsened = [], [], [], []
        for r in rows:
            b = base.get(r["id"])
            if b is None or ver == baseline:
                continue
            now = r["status"]
            if now == b:
                continue
            if now == "pass":
                gained.append(r["id"])
            elif b == "pass":
                lost.append(r["id"])
            elif RANK[now] > RANK[b]:
                improved.append(r["id"])
            else:
                worsened.append(r["id"])
        out[ver] = dict(baseline=baseline, gained=gained, lost=lost, improved=improved, worsened=worsened,
                        passed=sum(r["status"] == "pass" for r in rows), n=len(rows))
    return out


def load_drawn(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["drawn"] if isinstance(d, dict) and "drawn" in d else d


def mc_corrections(mc_root, drawn_path, tracks_path=None):
    """Ed's 18 MC Q1 corrections plus the 00:44-00:45 Mhairi handoff coverage case, read-only."""
    p = os.path.join(mc_root, "v6_5", "score_names.py")
    score_source = os.path.join(os.path.dirname(HERE), "score_names_mc.py")
    if not os.path.isfile(score_source):
        score_source = os.path.join(os.path.dirname(os.path.dirname(HERE)), "patches", "score_names_mc.py")
    if not os.path.isfile(score_source):
        raise FileNotFoundError(f"corrected MC scorer missing: {score_source}")
    cwd = os.getcwd()
    os.chdir(mc_root)
    try:
        g = {"__name__": "sn", "__file__": p}
        exec(compile(open(score_source).read(), p, "exec"), g)
        drawn = load_drawn(drawn_path)
        corr = g["score_corrections"](drawn)
        cov = [c for c in g["coverage_cases"](drawn) if c["id"] == "ed_0045_t1143_mhairi_21"]
    finally:
        os.chdir(cwd)
    # The stored coverage frame f1349 is before the handoff (track 1143 starts at f1366), so also
    # score the handoff itself: track 1143 should be #21 Mhairi from f1366 to f1555.
    # Final drawn view: a name is only on screen if the box is drawn (conf >= 0.30, not staff) and is team A.
    idx = g_idx = None
    tp = tracks_path or os.path.join(mc_root, "v5", "tracks_cleaned_v5.json")
    with open(tp) as f:
        idx = index_tracks(json.load(f))

    def visible(fi, tid):
        t = idx.get(fi, {}).get(tid)
        if t is None or not is_drawn(t) or t.get("team") != "A":
            return None
        return label_of(drawn.get((fi, tid)))

    gt = g["GT"]["identity"]
    byid = {x.get("id"): x for x in gt}
    rows = []
    for r in corr:
        x = byid.get(r["id"], {})
        tid = x.get("track_id")
        fr = list(x.get("frames") or [])
        if r["id"] == "ed_1143_later_13" and len(fr) == 2:
            fr = list(range(fr[0], fr[1] + 1))
        row = dict(id=r["id"], scoring_passed=bool(r["passed"]), case_type=x.get("case_type"),
                   truth=x.get("truth_number"))
        if tid is not None and fr:
            row["pickle_first"] = label_of(drawn.get((fr[0], tid)))
            row["visible_first"] = visible(fr[0], tid)
            truth = x.get("truth_number")
            wants_name = x.get("case_type") == "correct_name" or r["id"] == "ed_5245_chloe_22" or \
                (x.get("drawn_label_noted") is None and x.get("truth_not_number") is None and truth is not None
                 and x.get("case_type") is None)
            row["expected_name_visible"] = (visible(fr[0], tid) == str(truth)) if truth is not None else None
            row["passes_scoring_but_expected_name_not_drawn"] = bool(r["passed"] and truth is not None
                                                                   and visible(fr[0], tid) != str(truth)
                                                                   and x.get("case_type") != "wrong_name_regression")
        rows.append(row)
    hand = [visible(fi, 1143) for fi in range(1366, 1556)]
    named = sum(v == "21" for v in hand)
    return dict(corrections_passed=sum(r["passed"] for r in corr), corrections_n=len(corr),
                corrections_failed=[r["id"] for r in corr if not r["passed"]],
                corrections_detail=rows,
                passes_scoring_but_expected_name_not_drawn=[r["id"] for r in rows if r.get("passes_scoring_but_expected_name_not_drawn")],
                mhairi_coverage_f1349=cov[0]["drawn"] if cov else None,
                mhairi_handoff_named=named, mhairi_handoff_frames=len(hand),
                mhairi_handoff_status="pass" if named >= 0.8 * len(hand) else ("partial" if named else "fail"))


def format_table(results_by_version, trades):
    versions = list(results_by_version)
    ids = [r["id"] for r in results_by_version[versions[0]]]
    lines = ["case | " + " | ".join(versions)]
    for cid in ids:
        cells = []
        for v in versions:
            cells.append(next(r["status"] for r in results_by_version[v] if r["id"] == cid))
        lines.append(cid + " | " + " | ".join(cells))
    for v in versions:
        t = trades[v]
        lines.append(f"{v}: {t['passed']}/{t['n']} pass; vs {t['baseline']} gained {t['gained'] or '-'} lost {t['lost'] or '-'} improved {t['improved'] or '-'} worsened {t['worsened'] or '-'}")
    return "\n".join(lines)


def bare_tag_drops(drawn, frames_idx, window=15, overlap_iou=0.10, max_gap=4):
    """Named-to-bare-tag drops on a continuous Tam track with no overlapping same-team box nearby.

    A drop is a frame where a drawn Tam box that carried a name on its previous drawn frame
    (at most max_gap frames earlier) is drawn with no name. It is counted when no other drawn
    same-team box overlaps that box (IoU >= overlap_iou) within window frames either side.
    Each drop records how many frames the box then stays bare."""
    def label(fi, tid):
        v = drawn.get((fi, tid))
        if v is None:
            return None
        return str(v[0] if isinstance(v, (tuple, list)) else v)

    def overlap(a, b):
        w = min(a[2], b[2]) - max(a[0], b[0])
        h = min(a[3], b[3]) - max(a[1], b[1])
        if w <= 0 or h <= 0:
            return 0.0
        i = w * h
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
        return i / u if u > 0 else 0.0

    def visible(t):
        return t is not None and t.get("conf", 1) >= 0.30 and not t.get("staff") and t.get("team") == "A"

    seq = {}
    for fi in sorted(frames_idx):
        for tid, t in frames_idx[fi].items():
            if visible(t):
                seq.setdefault(tid, []).append(fi)
    drops = []
    for tid, fs in seq.items():
        labels = [label(fi, tid) for fi in fs]
        for k in range(1, len(fs)):
            if labels[k - 1] is None or labels[k] is not None or fs[k] - fs[k - 1] > max_gap:
                continue
            fi = fs[k]
            crossed = False
            for f in range(fi - window, fi + window + 1):
                row = frames_idx.get(f)
                if not row or not visible(row.get(tid)):
                    continue
                box = row[tid]["bbox"]
                if any(o != tid and visible(t) and overlap(box, t["bbox"]) >= overlap_iou for o, t in row.items()):
                    crossed = True
                    break
            if crossed:
                continue
            j = k
            while j + 1 < len(fs) and labels[j + 1] is None and fs[j + 1] - fs[j] <= max_gap:
                j += 1
            drops.append(dict(track_id=tid, frame=fi, number=labels[k - 1], bare_frames=fs[j] - fi + 1, bare_until=fs[j]))
    drops.sort(key=lambda d: (d["frame"], d["track_id"]))
    return drops


def crossing_drops(drawn, frames_idx, window=30, reach=1.5, min_named=5):
    """Pairs of named Tam players who both lose their names at the same place and time.

    A loss is the last named frame of a run of at least min_named frames, after which that name
    is not drawn on any box for the next window frames. Two losses form a crossing drop when they
    fall within window frames and within reach box heights of each other."""
    def label(fi, tid):
        v = drawn.get((fi, tid))
        if v is None:
            return None
        return str(v[0] if isinstance(v, (tuple, list)) else v)

    runs, seen = {}, {}
    for fi in sorted(frames_idx):
        for tid, t in frames_idx[fi].items():
            if t.get("conf", 1) < 0.30 or t.get("staff") or t.get("team") != "A":
                continue
            n = label(fi, tid)
            if n is None:
                continue
            seen.setdefault(n, []).append(fi)
            r = runs.setdefault((tid, n), [])
            if r and fi - r[-1][1] <= 10:
                r[-1][1] = fi
                r[-1][2] += 1
            else:
                r.append([fi, fi, 1])
    import bisect
    losses = []
    for (tid, n), rs in runs.items():
        fs = seen[n]
        for a, b, k in rs:
            if k < min_named:
                continue
            j = bisect.bisect_right(fs, b)
            if j < len(fs) and fs[j] <= b + window:
                continue
            losses.append((b, tid, n, frames_idx[b][tid]["bbox"]))
    losses.sort()
    out, used = [], set()
    for i, (f, tid, n, bb) in enumerate(losses):
        if i in used:
            continue
        for j in range(i + 1, len(losses)):
            g, tid2, n2, cc = losses[j]
            if g - f > window:
                break
            if j in used or n2 == n or tid2 == tid:
                continue
            h = ((bb[3] - bb[1]) + (cc[3] - cc[1])) / 2.0
            dx = ((bb[0] + bb[2]) - (cc[0] + cc[2])) / 2.0
            dy = ((bb[1] + bb[3]) - (cc[1] + cc[3])) / 2.0
            if h > 0 and (dx * dx + dy * dy) ** 0.5 <= reach * h:
                used.update((i, j))
                out.append(dict(frame=f, tracks=[tid, tid2], numbers=[n, n2], frames=[f, g]))
                break
    return out


def _stage_helper(*folders):
    import importlib.util
    for folder in folders:
        p = os.path.join(os.path.abspath(folder), "stage_routing.py")
        if os.path.isfile(p):
            spec = importlib.util.spec_from_file_location("stage_routing", p)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError("stage_routing.py missing; cannot score single-digit cases")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--version", action="append", required=True, help="NAME=DRAWN.pkl:TRACKS.json")
    ap.add_argument("--baseline", default="v6.16d")
    ap.add_argument("--cases", default=None)
    ap.add_argument("--dn-root", "--root", default=os.getcwd(), help="analysis root for --cases and the new run folder")
    ap.add_argument("--mc-root", default=None)
    ap.add_argument("--mc", action="append", default=[], help="NAME=MC_DRAWN.pkl[:MC_TRACKS.json] for Ed's 18 MC corrections (tracks default to v5)")
    ap.add_argument("--pitch-cache", default=None, help="optional pitch_cache.pkl for the pitch fallback")
    ap.add_argument("--ball", action="append", default=[], help="NAME=BALL.json for a version; defaults to the cases file default_ball")
    a = ap.parse_args(argv)

    root = os.path.abspath(a.dn_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    import safe_output as wg
    cases = load_cases(a.cases)
    wg.begin_run(root, "mc_regression" if cases.get("game_id") == "mc_q1" else "dn_regression")
    pitch = None
    if a.pitch_cache:
        with open(a.pitch_cache, "rb") as f:
            pitch = pickle.load(f)["pitch"]
    results, inputs, bare, cross = {}, {}, {}, {}
    kit_hits = {}
    kit = None
    if cases.get("kit_check"):
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import kit_regression
        kit = kit_regression.load_kit(root, cases["kit_check"])
    balls = dict(x.split("=", 1) for x in a.ball)
    trips = {}
    bH = bV = None
    if cases.get("default_ball"):
        bH, bV = _ball_mod().load_h(os.path.join(root, cases.get("homography", "_pipeline/pitch_H.npz")))
    for spec in a.version:
        name, paths = spec.split("=", 1)
        bpath = balls.get(name) or (os.path.join(root, cases["default_ball"]) if cases.get("default_ball") else None)
        if bpath:
            set_ball(_ball_mod().load_ball(bpath), bH, bV)
            trips[name] = _ball_mod().round_trip_sweep(BALL_CTX)
        dpath, tpath = paths.split(":", 1)
        with open(tpath) as f:
            idx = index_tracks(json.load(f))
        drawn_v = load_drawn(dpath)
        stage_inputs = None
        if any(c.get("stage", "final") != "final" and c.get("status") != "superseded" for c in cases["cases"]):
            import types
            results[name], stage_inputs = _stage_helper(HERE).score_routed(
                types.SimpleNamespace(score_cases=score_cases, index_tracks=index_tracks), cases, drawn_v, idx, dpath, root, pitch=pitch)
        else:
            results[name] = score_cases(cases, drawn_v, idx, pitch)
        bare[name] = bare_tag_drops(drawn_v, idx)
        cross[name] = crossing_drops(drawn_v, idx)
        if kit is not None:
            kit_hits[name] = kit_regression.opposition_kit_on_a(kit, idx)
        inputs[name] = dict(drawn=dpath, tracks=tpath)
        if stage_inputs is not None:
            inputs[name]["single_digit"] = stage_inputs
        if bpath:
            inputs[name]["ball"] = bpath
    base = a.baseline if a.baseline in results else list(results)[0]
    trades = trade_off(results, base)
    mc = {}
    if a.mc:
        mc_root = os.path.abspath(a.mc_root or os.path.join(root, "..", "tam_vs_mc_q1_analysis"))
        for spec in a.mc:
            name, dpath = spec.split("=", 1)
            tpath = None
            if ":" in dpath:
                dpath, tpath = dpath.split(":", 1)
            mc[name] = mc_corrections(mc_root, dpath, tpath)
    table = format_table(results, trades)
    pending = [c["id"] for c in cases["cases"] if c.get("to_confirm") and c.get("status") != "superseded"]
    if pending:
        table += "\n" + "to confirm (reported only, not gating): " + ", ".join(pending)
    print(table)
    for name, m in mc.items():
        print(f"MC {name}: corrections {m['corrections_passed']}/{m['corrections_n']} failed {m['corrections_failed'] or '-'}; pass in scoring but expected name not drawn: {m['passes_scoring_but_expected_name_not_drawn'] or '-'}; Mhairi handoff f1366-1555 {m['mhairi_handoff_status']} ({m['mhairi_handoff_named']}/{m['mhairi_handoff_frames']})")
    for name, d in bare.items():
        print(f"bare-tag drops {name}: {len(d)} ({sum(x['bare_frames'] for x in d)} bare frames)")
    for name, d in cross.items():
        print(f"crossing drops {name}: {len(d)}")
    for name, d in kit_hits.items():
        print(f"opposition kit on team A {name}: {len(d)} tracks ({sum(x['frames'] for x in d)} frames)")
    for name, d in trips.items():
        print(f"ball round trips {name}: {len(d)}")
    prefix = "mc_regression" if cases.get("game_id") == "mc_q1" else "dn_regression"
    wg.dump_json(cases, wg.out_path(prefix + "_cases.json"))
    wg.dump_json(dict(ball_round_trips=trips, opposition_kit_on_a=kit_hits, inputs=inputs, results=results, trade_off=trades, mc=mc, table=table, bare_tag_drops=bare, crossing_drops=cross),
                 wg.out_path(prefix + "_results.json"))
    with wg.guarded_open(wg.out_path(prefix + "_table.txt"), "w") as f:
        f.write(table + "\n")
    print("run folder", wg.run_dir())


if __name__ == "__main__":
    main()
