#!/usr/bin/env python3
"""Rendered-film gate: check the delivered MP4 against every previously fixed case.

The regression cases and the scorers read the drawn-names pickle. The canonical renderer draws
names from the tracks JSON, so a name that is in the drawn pickle but not in the tracks passes
those checks and is still missing from the film. This gate closes that hole:

1. Film data: every drawn box in the tracks JSON the renderer read must carry the same name the
   renderer draws from it (roster_profile with roster_confirmed, team agreeing) as the render's
   drawn-names pickle gives it.
2. Cases: the regression cases are scored twice with the unchanged regression scorer, once on the
   drawn pickle and once on the names the renderer draws from the tracks. A case that passes on the
   drawn pickle ("previously fixed") must also pass on the rendered names.
3. Pixels: for every previously fixed case that expects a name, frames of the case window are read
   from the MP4 and the badge above each checked box is measured. A named badge ("#4 #4")
   is as wide as its text; a bare badge ("#6 A") is much narrower. The share of frames showing the
   named badge must meet the case's min_share.
4. the owner's game A corrections: each correction whose track is drawn must show its name on the film.

Extra moments (for example #2 at game B 00:51) can be reported with --extra; they are listed but do
not decide the gate unless --extra-gates is given.

Usage:
  rendered_film_gate.py --game game_b --video FILM.mp4 --tracks TRACKS.json --drawn DRAWN.pkl
      --cases CASES.json --eval-dir REGRESSION_DIR --roster-root ANALYSIS_ROOT --out OUT.json
      [--run-dir RUN_DIR] [--game_a-root GAME_A_ROOT] [--extra "label:frames:track_ids:number"]
"""
import argparse
import json
import os
import pickle
import sys

import cv2
import numpy as np

SIDE_GK = {"A": ("A_gk", "gk_A", "A_goalkeeper"), "B": ("B_gk", "gk_B", "B_goalkeeper")}
MIN_CONF = 0.30


def label_of(v):
    if v is None:
        return None
    if isinstance(v, (tuple, list)):
        return None if not v or v[0] is None else str(v[0])
    return str(v)


def renderer_name(t, team):
    """The roster number the canonical renderer draws on this box, or None (same rules as render_overlay)."""
    prof = t.get("roster_profile")
    if not prof:
        return None
    if prof.get("team") is not None and prof.get("team") != team:
        if team not in SIDE_GK.get(prof.get("team"), ()):
            return None
    if not t.get("roster_confirmed"):
        return None
    if t.get("confirmed_jersey") is not None and str(prof.get("jersey_number")) != str(t.get("confirmed_jersey")):
        return None
    return None if prof.get("jersey_number") is None else str(prof["jersey_number"])


def is_drawn(t):
    return t.get("conf", 1) >= MIN_CONF and not t.get("staff")


def roster_names(root):
    out = {}
    p = os.path.join(root, "_pipeline", "varsity_home_roster.json")
    if os.path.exists(p):
        for num, v in json.load(open(p)).get("players", {}).items():
            if isinstance(v, dict) and v.get("first_name"):
                out[str(num)] = (v["first_name"] + " " + (v.get("last_name") or "")).strip()
    return out


def badge_width(text):
    return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 6


def blue_mask(px):
    b, g, r = [px[..., i].astype(int) for i in range(3)]
    return (b > 140) & (b - g > 50) & (b - r > 80)


def load_label_layout(paths):
    """Merge layout files written by the renderer: film frame -> list of [track_id, x0, y0, x1, y1, text]."""
    frames = {}
    size = None
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("frames"), dict):
            raise SystemExit(f"invalid label layout: {path}")
        if size is not None and data.get("source_size") != size:
            raise SystemExit(f"label layout frame sizes differ: {path}")
        size = data.get("source_size")
        for fi, rows in data["frames"].items():
            key = int(fi)
            if key in frames and frames[key] != rows:
                raise SystemExit(f"conflicting label layouts for frame {fi}: {path}")
            frames[key] = rows
    return dict(frames=frames, source_size=size or [1920, 1080])


def label_position(film, t):
    """Top-left of the label the renderer drew for this box, in source pixels."""
    layout = getattr(film, "layout", None)
    if layout is None:
        x1, y1 = [int(round(v)) for v in t["bbox"][:2]]
        return x1, max(0, y1 - 20), y1
    for row in layout["frames"].get(int(t["_frame"]), []):
        if row[0] == t["track_id"]:
            return int(row[1]), int(row[2]), int(row[4])
    return None


def measured_badge_width(img, t, sx, sy, film=None):
    """Width in source pixels of the blue badge drawn for this box, or None if no badge is visible."""
    if film is not None and getattr(film, "layout", None) is not None:
        pos = label_position(film, t)
        if pos is None:
            return None
        x1, y0, y1 = pos
    else:
        x1, y1 = [int(round(v)) for v in t["bbox"][:2]]
        y0 = max(0, y1 - 20)
    X = lambda v: int(round(v * sx))
    Y = lambda v: int(round(v * sy))
    band = img[Y(y0 + 3):Y(y1 - 3), X(max(0, x1)):X(x1 + 320)]
    if band.size == 0:
        return None
    cols = blue_mask(band).mean(axis=0) > 0.5
    if cols[:max(1, X(6))].mean() < 0.5:
        return None  # badge start not visible (covered or off screen)
    # Badge extent: from the badge start to the last blue column. Letters or a crossing box can
    # split the blue bar, so breaks inside the badge are allowed up to about one badge height.
    reach = max(4, int(round(band.shape[0] * 1.2)))
    w, gap = 0, 0
    for c in cols:
        if c:
            w += gap + 1
            gap = 0
        else:
            gap += 1
            if gap > reach:
                break
    return w / sx


class Film:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open video {path}")
        self.cache = {}
        self.w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        self.h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    def frame(self, fi):
        if fi not in self.cache:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, im = self.cap.read()
            self.cache[fi] = im if ok else None
        return self.cache[fi]


def film_shows_name(film, t, number, names, sx, sy):
    im = film.frame(t["_frame"])
    if im is None:
        return None, None
    w = measured_badge_width(im, t, sx, sy, film=film)
    if w is None:
        # A missing badge is a failed measurement, not a skipped one.
        return False, None
    name = names.get(str(number))
    named_text = f"#{number} {name}" if name else f"#{number}"
    bare_text = f"#{t['track_id']} A"
    wn, wb = badge_width(named_text), badge_width(bare_text)
    if wn < wb + 20:
        return None, w  # name too short to tell apart by width
    return bool(w >= (wn + wb) / 2.0), w


KNOWN_FAILURES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rendered_film_known_failures.json")
# Adding an exception requires an explicit change here and a new approval; clearing entries needs no code change.
# The exact list approved by the owner. Removing or editing an entry requires a recorded approval.
PROTECTED_KNOWN_FAILURES = (('game_b', 'umpire_identity_count', 'frame:9287', 'tracked on #24 duplicate umpire box'),
    ('game_b', 'umpire_identity_count', 'frame:9288', 'tracked on #24 duplicate umpire box'),
    ('game_b', 'umpire_identity_count', 'frame:9289', 'tracked on #24 duplicate umpire box'),
    ('game_b', 'umpire_identity_count', 'frame:9290', 'tracked on #24 duplicate umpire box'),
    ('game_a', 'game_a_corrections', 'owner_p4_13_early', "tracked on #23/#8; removal needs the owner's yes"),
    ('game_a', 'game_a_corrections', 'owner_61_13', "tracked on #23/#8; removal needs the owner's yes"),
    ('game_a', 'game_a_corrections', 'owner_68_p20', "tracked on #23/#8; removal needs the owner's yes"),
    ('game_a', 'game_a_corrections', 'owner_71_named', "tracked on #23/#8; removal needs the owner's yes"),
    ('game_a', 'game_a_corrections', 'owner_1215_5095', "tracked on #23/#8; removal needs the owner's yes"),
    ('game_a', 'game_a_corrections', 'owner_double21_1143_clash', "tracked on #23/#8; removal needs the owner's yes"),
    ('game_a', 'game_a_corrections', 'owner_1143_later_13', "tracked on #23/#8; removal needs the owner's yes"))
ALLOWED_KNOWN_FAILURES = frozenset(PROTECTED_KNOWN_FAILURES)
# Only these game A cases may also fail name scoring, and only because the expected player is unnamed.
KNOWN_UNNAMED_MC = frozenset(('owner_p4_13_early', 'owner_61_13', 'owner_68_p20', 'owner_71_named', 'owner_1215_5095'))


def _kf(e):
    if not isinstance(e, dict) or set(e) != {"game", "check", "id", "tracking"}:
        raise ValueError(f"invalid known-failure entry: {e}")
    if not all(isinstance(e[x], str) and e[x].strip() for x in e):
        raise ValueError(f"invalid known-failure entry: {e}")
    return (e["game"], e["check"], e["id"], e["tracking"])


def known_failures(game, path=KNOWN_FAILURES_FILE, check="game_a_corrections"):
    """Exact correction ids allowed to fail on this game. Any malformed or unapproved change fails the gate closed."""
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict) or set(data) != {"note", "clearing_requirement", "known_failures", "approved_changes"}:
        raise ValueError("invalid known-failures file")
    if not isinstance(data["known_failures"], list) or not isinstance(data["approved_changes"], list):
        raise ValueError("known_failures and approved_changes must be lists")
    expected = list(PROTECTED_KNOWN_FAILURES)
    for change in data["approved_changes"]:
        fields = {"before", "after", "approved_by", "approved_at", "note"}
        if not isinstance(change, dict) or set(change) != fields:
            raise ValueError("changing known failures requires an explicit the owner approval note")
        before = _kf(change["before"])
        after = None if change["after"] is None else _kf(change["after"])
        if (change["approved_by"] != "the owner"
                or not isinstance(change["approved_at"], str) or not change["approved_at"].strip()
                or not isinstance(change["note"], str)
                or "the owner approved" not in change["note"]
                or before[2] not in change["note"]):
            raise ValueError("changing known failures requires an explicit note saying the owner approved the named case")
        if before not in expected or before == after:
            raise ValueError(f"invalid known-failure change: {change}")
        expected[expected.index(before)] = after
        expected = [e for e in expected if e is not None]
    actual = [_kf(e) for e in data["known_failures"]]
    ids = [e[:3] for e in actual]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate known-failure entry")
    if actual != expected:
        raise ValueError("known-failures list changed without an explicit the owner approval note")
    return [e for e in data["known_failures"] if e["game"] == game and e["check"] == check]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True, choices=["game_b", "game_a"])
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True, help="tracks JSON given to the renderer")
    ap.add_argument("--drawn", required=True, help="drawn-names pickle of the same render")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--eval-dir", required=True, help="folder with eval_game_b_regression_cases_v8.py")
    ap.add_argument("--roster-root", required=True)
    ap.add_argument("--game_a-root", default=None, help="score the owner's 18 game A corrections on the film (game_a)")
    ap.add_argument("--extra", action="append", default=[], help="label:f0-f1:tid[,tid]:number")
    ap.add_argument("--extra-gates", action="store_true")
    ap.add_argument("--max-frames-per-check", type=int, default=30)
    ap.add_argument("--label-layout", action="append", default=[],
                    help="layout JSON exported by the renderer; default <video>.labels.json")
    ap.add_argument("--legacy-label-positions", action="store_true",
                    help="only for films from renderers before label layout: labels were drawn just above each box")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--single-digit", default=None, help="single-digit pickle; default: same run as --drawn")
    ap.add_argument("--single-digit-tracks", default=None, help="default: ROOT/v5/tracks_cleaned_v5.json")
    a = ap.parse_args()

    sys.path.insert(0, a.eval_dir)
    import eval_game_b_regression_cases_v8 as ev

    T = json.load(open(a.tracks))
    D = pickle.load(open(a.drawn, "rb"))
    drawn = D["drawn"] if isinstance(D, dict) and "drawn" in D else D
    names = roster_names(a.roster_root)
    idx = ev.index_tracks(T)

    # 1. film data: tracks as rendered vs drawn pickle
    rendered = {}
    mism = []
    for fi, row in idx.items():
        for tid, t in row.items():
            rn = renderer_name(t, t.get("team", "B"))
            if rn is not None:
                rendered[(fi, tid)] = (rn, "rendered")
            if not is_drawn(t):
                continue
            game_b = label_of(drawn.get((fi, tid))) if t.get("team") == "A" else None
            rn_a = rn if t.get("team") == "A" else None
            if game_b != rn_a:
                mism.append([fi, tid, game_b, rn_a])
    data_check = dict(status="PASS" if not mism else "FAIL", mismatched_boxes=len(mism), examples=mism[:20])

    # 2. cases on drawn pickle vs on rendered names
    cases = ev.load_cases(a.cases)
    # Every promotion checks the promoted single-digit cases, even when given an older case set.
    here = os.path.dirname(os.path.abspath(__file__))
    required_stage = os.path.join(here, "stage_cases", a.game + ".json")
    config_file = os.path.join(here, "promotion_qa_config.json")
    if os.path.isfile(config_file):
        with open(config_file) as f:
            stage_cfg = json.load(f).get("single_digit_cases", {})
        if stage_cfg.get(a.game):
            required_stage = os.path.join(here, stage_cfg[a.game])
            if not os.path.isfile(required_stage):
                raise SystemExit("required single-digit cases missing: " + required_stage)
            required = ev.load_cases(required_stage)["cases"]
            by_id = {c["id"]: c for c in cases["cases"]}
            added = []
            for c in required:
                if c["id"] not in by_id:
                    added.append(c)
                elif by_id[c["id"]].get("stage", "final") != "single_digit" or by_id[c["id"]].get("status") == "superseded":
                    raise SystemExit("required single-digit case no longer checks its stage: " + c["id"])
            cases = dict(cases, cases=list(cases["cases"]) + added)
    staged = [c for c in cases["cases"] if c.get("stage", "final") != "final" and c.get("status") != "superseded"]
    stage_results, stage_inputs = [], None
    final_cases = cases
    if staged:
        stage_results, stage_inputs = _stage_helper(here, a.eval_dir).score_routed(
            ev, dict(cases, cases=staged), drawn, idx, a.drawn, a.roster_root, game=a.game,
            single_digit=a.single_digit, single_digit_tracks=a.single_digit_tracks)
        final_cases = dict(cases, cases=[c for c in cases["cases"] if c.get("stage", "final") == "final"])
    on_drawn = {r["id"]: r for r in ev.score_cases(final_cases, drawn, idx)}
    on_film_data = {r["id"]: r for r in ev.score_cases(final_cases, rendered, idx)}
    case_rows = []
    for cid, r in on_drawn.items():
        f = on_film_data[cid]
        fixed = r["status"] == "pass"
        case_rows.append(dict(id=cid, moment=r.get("moment"), drawn=r["status"], rendered_names=f["status"],
                              previously_fixed=fixed,
                              lost_on_film_data=bool(fixed and f["status"] != "pass")))
    for r in stage_results:
        case_rows.append(dict(id=r["id"], moment=r.get("moment"), stage="single_digit",
                              drawn=r["status"], rendered_names="not_applicable",
                              previously_fixed=False, lost_on_film_data=False))
    lost = [c["id"] for c in case_rows if c["lost_on_film_data"]]

    # 3. pixels
    film = Film(a.video)
    layout_paths = a.label_layout or ([a.video + ".labels.json"] if os.path.isfile(a.video + ".labels.json") else [])
    if layout_paths:
        film.layout = load_label_layout(layout_paths)
    elif a.legacy_label_positions:
        film.layout = None
    else:
        raise SystemExit("label layout missing: render with the current renderer or pass --label-layout")
    src_w = max(t["bbox"][2] for row in idx.values() for t in row.values())
    sx, sy = film.w / 1920.0, film.h / 1080.0
    case_by_id = {c["id"]: c for c in cases["cases"]}
    pixel_rows = []
    for c in case_rows:
        if not c["previously_fixed"]:
            continue
        case = case_by_id[c["id"]]
        for check in case["checks"]:
            if "expect_number" not in check and "expect_named_one_of" not in check:
                continue
            f0, f1 = check.get("frames") or case["frames"]
            frames = list(range(f0, f1 + 1))
            step = max(1, len(frames) // a.max_frames_per_check)
            usable = named = 0
            samples = []
            for fi in frames[::step]:
                boxes = ev.find_boxes(idx, None, fi, check)
                for b in boxes:
                    if b.get("team") != "A":
                        continue
                    want = label_of(drawn.get((fi, b["track_id"])))
                    if want is None:
                        continue
                    b = dict(b, _frame=fi)
                    ok, w = film_shows_name(film, b, want, names, sx, sy)
                    if ok is None:
                        continue
                    usable += 1
                    named += ok
                    if len(samples) < 6:
                        samples.append(dict(frame=fi, track_id=b["track_id"], drawn=want, badge_width=None if w is None else round(w, 1), named=ok))
            share = named / usable if usable else None
            need = check.get("min_share", 0.8)
            status = "fail" if usable == 0 else ("pass" if share >= need else "fail")
            pixel_rows.append(dict(case=c["id"], check=check["id"], usable=usable, named=named,
                                   share=None if share is None else round(share, 3), need=need,
                                   status=status, samples=samples))
    pixel_fail = [p for p in pixel_rows if p["status"] == "fail"]

    # 4. game A corrections
    corr = None
    if a.game == "game_a" and a.game_a_root:
        p = os.path.join(a.game_a_root, "v6_5", "score_names.py")
        score_source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "score_names_game_a.py")
        if not os.path.isfile(score_source):
            score_source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "patches", "score_names_game_a.py")
        cwd = os.getcwd()
        os.chdir(a.game_a_root)
        try:
            g = {"__name__": "sn", "__file__": p}
            exec(compile(open(score_source).read(), p, "exec"), g)
        finally:
            os.chdir(cwd)
        gt = {x.get("id"): x for x in g["GT"]["identity"]}
        rows = []
        for r in ev.game_a_corrections(a.game_a_root, a.drawn, a.tracks)["corrections_detail"]:
            x = gt.get(r["id"], {})
            tid, fr = x.get("track_id"), list(x.get("frames") or [])
            row = dict(id=r["id"], scoring_passed=r["scoring_passed"], track_id=tid)
            if not r["scoring_passed"] and tid is not None and fr:
                row["unnamed_miss"] = label_of(drawn.get((fr[0], tid))) is None
            if tid is not None and fr and r.get("truth") is not None and r["scoring_passed"]:
                seen = []
                for fi in (fr if len(fr) > 1 and fr[-1] - fr[0] < 200 else fr[:1]):
                    t = idx.get(fi, {}).get(tid)
                    if t is None or not is_drawn(t) or t.get("team") != "A":
                        continue
                    want = label_of(drawn.get((fi, tid)))
                    if want is None:
                        continue
                    ok, w = film_shows_name(film, dict(t, _frame=fi), want, names, sx, sy)
                    if ok is not None:
                        seen.append(ok)
                row["film_named"] = (sum(seen) >= 0.8 * len(seen)) if seen else False
                row["film_frames_measured"] = len(seen)
            rows.append(row)
        corr = dict(rows=rows, film_failed=[r["id"] for r in rows if r.get("film_named") is False])

    # extra moments, reported
    extras = []
    for spec in a.extra:
        label, fr, tids, num = spec.split(":")
        f0, f1 = [int(v) for v in fr.split("-")]
        ids = [int(v) for v in tids.split(",")]
        per = []
        for fi in range(f0, f1 + 1):
            row = idx.get(fi, {})
            vis = [row[t] for t in ids if t in row and is_drawn(row[t])]
            if not vis:
                per.append(dict(frame=fi, visible=False))
                continue
            got = []
            for t in vis:
                ok, w = film_shows_name(film, dict(t, _frame=fi), num, names, sx, sy)
                got.append(dict(track_id=t["track_id"], drawn=label_of(drawn.get((fi, t["track_id"]))),
                                rendered=renderer_name(t, t.get("team")), film_named=ok,
                                badge_width=None if w is None else round(w, 1)))
            per.append(dict(frame=fi, visible=True, boxes=got))
        shown = [p for p in per if p["visible"]]
        good = [p for p in shown if any(b["film_named"] for b in p["boxes"])]
        extras.append(dict(label=label, frames=[f0, f1], track_ids=ids, expect_number=num,
                           visible_frames=len(shown), frames_named_on_film=len(good),
                           status="pass" if shown and len(good) == len(shown) else "fail", detail=per))

    allowed = {e["id"]: e for e in known_failures(a.game)}
    known = []
    blocking = []
    if data_check["status"] != "PASS":
        blocking.append(dict(check="film_data", id="film_data"))
    for r in stage_results:
        if r["status"] != "pass":
            blocking.append(dict(check="single_digit", id=r["id"]))
    for cid in lost:
        blocking.append(dict(check="rendered_names", id=cid))
    for cid in dict.fromkeys(p["case"] for p in pixel_fail):
        blocking.append(dict(check="pixels", id=cid))
    if a.game == "game_a" and corr is None:
        blocking.append(dict(check="game_a_corrections", id="game_a_corrections_not_run"))
    if corr:
        for row in corr["rows"]:
            failed_scoring = not row["scoring_passed"]
            failed_film = row.get("film_named") is False
            if not failed_film and not failed_scoring:
                continue
            item = dict(check="game_a_corrections", id=row["id"], film_failed=failed_film, scoring_failed=failed_scoring)
            if row["id"] in allowed and (not failed_scoring or (
                    row["id"] in KNOWN_UNNAMED_MC and row.get("unnamed_miss") is True)):
                known.append(dict(item, tracking=allowed[row["id"]]["tracking"]))
            else:
                blocking.append(item)

    overall = not blocking
    if a.extra_gates and any(e["status"] != "pass" for e in extras):
        overall = False
    out = dict(gate="rendered_film_gate", game=a.game, video=a.video, tracks=a.tracks, drawn=a.drawn, cases=a.cases,
               status="PASS" if overall else "FAIL", film_data=data_check,
               previously_fixed=sum(c["previously_fixed"] for c in case_rows),
               lost_on_film_data=lost, case_results=case_rows, pixels=pixel_rows,
               pixel_failures=[p["case"] for p in pixel_fail], game_a_corrections=corr, extra=extras,
               known_failures=known, blocking_failures=blocking, known_failures_file=KNOWN_FAILURES_FILE)
    if staged:
        out["single_digit_inputs"] = stage_inputs
        out["single_digit_results"] = stage_results
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print_result = dict(status=out["status"], film_data=data_check["status"], mismatched_boxes=len(mism),
                          previously_fixed=out["previously_fixed"], lost_on_film_data=lost,
                          pixel_failures=out["pixel_failures"],
                          game_a_corrections_film_failed=None if corr is None else corr["film_failed"],
                          known_failures=[k["id"] for k in known], blocking_failures=blocking,
                          extra={e["label"]: [e["status"], e["frames_named_on_film"], e["visible_frames"]] for e in extras})
    print(json.dumps(print_result))
    ok = out["status"] == "PASS"
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
