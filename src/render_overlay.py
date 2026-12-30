#!/usr/bin/env python3
"""Combined ball + player + team-colour + live match-stats overlay renderer.

python src/render_overlay.py --video clip.mp4 --tracks tracks_stitched.json --out overlay.mp4 \
    [--teams teams.json] [--ball ball_dets.json] [--homography pitch_H.npz] \
    [--player-profiles player_profiles.json] [--stats-json match_stats.json] \
    [--start 0 --end -1] [--title "Clip 1"]

Players: boxes from the track file, coloured by team. Team labels come from --teams (the teams.json written
by adaptive_kit_v3.py, aligned with the input tracks) or from the "team" field that stitch_tracks.py writes on
each output box. Team A (darker kit) is drawn blue, Team B (lighter kit) white, umpire amber/orange
(UMP #<id>), gk purple/magenta (GK #<id>), and legacy other grey (#<id>).
Ball: optional ball detection file {"frames": [{"frame": i, "ball": [x, y]}, ...]}; the last few detections
are joined into a short fading trail. When --homography is provided, past trail points are projected onto
the turf via their frame homography and re-projected onto the current frame so the trail stays pinned to
the turf during camera pans and zooms.
Stats HUD: optional --stats-json (from match_stats.py) draws a compact, semi-transparent broadcast HUD
in the top-right corner showing live cumulative Territory %, Possession %, Circle Entries, and Ball Coverage.
Output is encoded to H.264 yuv420p via ffmpeg (default 1280x720, configurable via --out-size).
"""
import argparse, json, subprocess, collections
import cv2, numpy as np
from ball_homography import load_homography
import safe_output

TEAMCOL = {
    "A": (200, 90, 30),        # blue (BGR)
    "B": (245, 245, 245),      # white
    "umpire": (0, 165, 255),   # amber/orange
    "gk": (190, 90, 190),      # purple/magenta
    "other": (150, 150, 150),  # grey (backwards-compatible)
}


def format_badge_text(team, track_id, profile=None, show_team_suffix=False, umpire_label=None):
    if team == "umpire":
        return umpire_label if umpire_label else f"UMP #{track_id}"
    num = profile.get("jersey_number") if isinstance(profile, dict) else None
    name = profile.get("player_name") if isinstance(profile, dict) else None
    if team == "gk":
        if num is not None:
            return f"GK #{num} {name}" if name else f"GK #{num}"
        return f"GK #{track_id}"
    if num is not None:
        if name:
            return f"#{num} {name}"
        return f"#{num} {team}" if team in ("A", "B") else f"#{num}"
    if show_team_suffix and team in ("A", "B"):
        return f"#{track_id} {team}"
    return f"#{track_id}"


_SIDE_GK = {"A": ("A_gk", "gk_A", "A_goalkeeper"), "B": ("B_gk", "gk_B", "B_goalkeeper")}


def resolve_track_profile(track, team, profiles_map=None):
    """Return the confirmed roster profile to draw on this box, or None."""
    prof = None
    if profiles_map is not None:
        prof = profiles_map.get(str(track.get("profile_track_id", track["track_id"])))
    if track.get("roster_profile"):
        prof = track["roster_profile"]
    if prof is not None and prof.get("team") is not None and prof.get("team") != team:
        if team not in _SIDE_GK.get(prof.get("team"), ()):
            prof = None
    if prof is not None:
        if not track.get("roster_confirmed"):
            prof = None
        elif track.get("confirmed_jersey") is not None and str(prof.get("jersey_number")) != str(track.get("confirmed_jersey")):
            prof = None
    return prof


def compute_trail_segments(pts, current_frame, homography=None, max_trail_speed=85.0,
                           max_trail_speed_yd=55.0, fps=29.97, max_frame_gap=3, frame_bounds=None):
    """Compute drawable ball trail segments ((x1, y1), (x2, y2), age) at current_frame."""
    if len(pts) < 2:
        return []
    if homography is not None:
        proj = homography.project_trail_points(pts, current_frame, frame_bounds=frame_bounds)
    else:
        proj = [(k, float(u), float(v), False) for k, u, v in pts]

    segments = []
    for (a_raw, a_p), (b_raw, b_p) in zip(zip(pts, proj), zip(pts[1:], proj[1:])):
        df = b_raw[0] - a_raw[0]
        if df <= 0 or df > max_frame_gap:
            continue
        if homography is not None and a_p[3] and b_p[3]:
            spd_yd = homography.pitch_speed_yd_s(
                a_raw[0], (a_raw[1], a_raw[2]), b_raw[0], (b_raw[1], b_raw[2]), fps=fps
            )
            if spd_yd is not None and spd_yd > max_trail_speed_yd:
                continue
        else:
            if float(np.hypot(b_raw[1] - a_raw[1], b_raw[2] - a_raw[2])) / df > max_trail_speed:
                continue
        age = current_frame - b_raw[0]
        segments.append(((a_p[1], a_p[2]), (b_p[1], b_p[2]), age))
    return segments


def get_frame_stats(stats_data, frame_idx):
    """Extract cumulative HUD metrics at frame_idx from match_stats.json."""
    if not isinstance(stats_data, dict):
        return None
    tl = stats_data.get("timeline")
    if not isinstance(tl, dict):
        return None
    arr = tl.get("terr_a_pct")
    if not arr:
        return None
    idx = max(0, min(int(frame_idx), len(arr) - 1))
    return {
        "terr_a_pct": float(tl["terr_a_pct"][idx]),
        "terr_b_pct": float(tl["terr_b_pct"][idx]),
        "poss_a_pct": float(tl["poss_a_pct"][idx]),
        "poss_b_pct": float(tl["poss_b_pct"][idx]),
        "circle_a": int(tl["circle_a"][idx]),
        "circle_b": int(tl["circle_b"][idx]),
        "ball_cov_pct": float(tl["ball_cov_pct"][idx]),
    }


def draw_stats_hud(img, frame_stats, team_a_label="Team A", team_b_label="Team B"):
    """Draw a compact, semi-transparent broadcast stats HUD in the top-right corner."""
    if frame_stats is None:
        return img
    h_img, w_img = img.shape[:2]
    scale = max(0.75, min(1.25, w_img / 1920.0))
    pad = int(round(12 * scale))
    box_w = int(round(360 * scale))
    box_h = int(round(156 * scale))
    x2 = w_img - pad
    x1 = max(pad, x2 - box_w)
    y1 = pad
    y2 = min(h_img - pad, y1 + box_h)

    ov = img.copy()
    cv2.rectangle(ov, (x1, y1), (x2, y2), (18, 24, 34), -1)
    cv2.addWeighted(ov, 0.72, img, 0.28, 0, img)
    cv2.rectangle(img, (x1, y1), (x2, y2), (110, 125, 145), 1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    f_hdr = 0.54 * scale
    f_row = 0.48 * scale
    lx = x1 + int(round(12 * scale))
    rx = x2 - int(round(12 * scale))
    col_a = (225, 130, 50)   # bright blue (BGR)
    col_b = (240, 240, 240)  # clean white
    col_txt = (235, 240, 245)
    col_dim = (175, 185, 200)

    # Header with team colour chips
    hy = y1 + int(round(22 * scale))
    cv2.rectangle(img, (lx, hy - int(round(10 * scale))), (lx + int(round(10 * scale)), hy), col_a, -1)
    cv2.putText(img, team_a_label[:12], (lx + int(round(15 * scale)), hy), font, f_hdr, col_txt, 1, cv2.LINE_AA)
    b_txt = team_b_label[:12]
    (btw, _), _ = cv2.getTextSize(b_txt, font, f_hdr, 1)
    bx = rx - btw
    cv2.rectangle(img, (bx - int(round(15 * scale)), hy - int(round(10 * scale))),
                  (bx - int(round(5 * scale)), hy), col_b, -1)
    cv2.putText(img, b_txt, (bx, hy), font, f_hdr, col_txt, 1, cv2.LINE_AA)
    cv2.line(img, (lx, hy + int(round(7 * scale))), (rx, hy + int(round(7 * scale))), (75, 90, 110), 1)

    def _draw_bar_row(row_y, label, pct_a, pct_b):
        cv2.putText(img, label, (lx, row_y), font, f_row, col_dim, 1, cv2.LINE_AA)
        val_txt = f"{pct_a:.0f}% | {pct_b:.0f}%"
        (vtw, _), _ = cv2.getTextSize(val_txt, font, f_row, 1)
        cv2.putText(img, val_txt, (rx - vtw, row_y), font, f_row, col_txt, 1, cv2.LINE_AA)
        by1 = row_y + int(round(5 * scale))
        by2 = by1 + int(round(7 * scale))
        bar_w = rx - lx
        frac = max(0.0, min(1.0, pct_a / max(1e-6, pct_a + pct_b)))
        split_x = lx + int(round(bar_w * frac))
        cv2.rectangle(img, (lx, by1), (split_x, by2), col_a, -1)
        cv2.rectangle(img, (split_x, by1), (rx, by2), col_b, -1)

    r1 = hy + int(round(28 * scale))
    _draw_bar_row(r1, "Territory", frame_stats["terr_a_pct"], frame_stats["terr_b_pct"])
    r2 = r1 + int(round(36 * scale))
    _draw_bar_row(r2, "Possession", frame_stats["poss_a_pct"], frame_stats["poss_b_pct"])

    r3 = r2 + int(round(34 * scale))
    cv2.putText(img, "Circle Entries", (lx, r3), font, f_row, col_dim, 1, cv2.LINE_AA)
    c_txt = f"{frame_stats['circle_a']}  |  {frame_stats['circle_b']}"
    (ctw, _), _ = cv2.getTextSize(c_txt, font, f_row, 1)
    cv2.putText(img, c_txt, (rx - ctw, r3), font, f_row, col_txt, 1, cv2.LINE_AA)

    r4 = r3 + int(round(24 * scale))
    cv2.putText(img, "Ball Coverage", (lx, r4), font, f_row, col_dim, 1, cv2.LINE_AA)
    bc_txt = f"{frame_stats['ball_cov_pct']:.1f}%"
    (bctw, _), _ = cv2.getTextSize(bc_txt, font, f_row, 1)
    cv2.putText(img, bc_txt, (rx - bctw, r4), font, f_row, (120, 230, 255), 1, cv2.LINE_AA)
    return img


def badge(img, text, x, y, col):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    y0 = max(0, y - th - 6)
    cv2.rectangle(img, (x, y0), (x + tw + 6, y0 + th + 6), col, -1)
    lum = 0.114 * col[0] + 0.587 * col[1] + 0.299 * col[2]
    cv2.putText(img, text, (x + 3, y0 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0) if lum > 140 else (255, 255, 255), 1, cv2.LINE_AA)


_BADGE_SIZES = {}


def _badge_size(text):
    s = _BADGE_SIZES.get(text)
    if s is None:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        s = _BADGE_SIZES[text] = (tw, th)
    return s


def _label_rect(text, x, y):
    tw, th = _badge_size(text)
    y0 = max(0, y - th - 6)
    return (x, y0, x + tw + 6, y0 + th + 6)


def _overlaps(a, b, pad=2):
    return min(a[2], b[2]) + pad > max(a[0], b[0]) and min(a[3], b[3]) + pad > max(a[1], b[1])


def radar_rect(img):
    """Area of the bottom-right radar inset, or None when the frame is too small to hold it."""
    h_img, w_img = img.shape[:2]
    w = 400 + 2 * 14
    h = 240 + 26 + 10
    if w_img < 1280 or h_img < 720:
        return None
    x0, y0 = w_img - w - 16, h_img - h - 16
    return (x0, y0, x0 + w, y0 + h)


def place_labels(img, items, ball=None):
    """Choose a spot for every label so no label is covered by another label, the ball ring or the radar.

    Returns [(text, x, y, col, moved)] where (x, y) is the badge anchor (same meaning as badge()).
    Labels keep their default spot above their box when it is free. A label that would be covered moves
    to the nearest free spot, preferring straight up, then sideways, then below its box. A label that
    runs past the left or right edge is pulled back inside the frame.
    """
    H, W = img.shape[:2]
    radar = radar_rect(img)
    fixed = []
    if radar is not None:
        fixed.append(radar)
    if ball is not None:
        bx, by = int(round(ball[0])), int(round(ball[1]))
        fixed.append((bx - 17, by - 17, bx + 17, by + 17))

    n = len(items)
    sizes = [_badge_size(t) for _, t, _ in items]
    defaults = []
    anchors = []
    for k, ((x1, y1, x2, y2), text, col) in enumerate(items):
        tw, th = sizes[k]
        lw = tw + 6
        ax = x1
        if ax + lw > W:
            ax = W - lw
        if ax < 0:
            ax = 0
        anchors.append(ax)
        y0 = max(0, y1 - th - 6)
        defaults.append((ax, y0, ax + lw, y0 + th + 6))

    def rect_at(k, cx, cy):
        tw, th = sizes[k]
        y0 = max(0, cy - th - 6)
        return (cx, y0, cx + tw + 6, y0 + th + 6)

    placed = []  # rects already taken
    result = [None] * n
    pending = set(range(n))

    def clash(rect, others, pad):
        x0, y0, x1, y1 = rect
        for ox0, oy0, ox1, oy1 in others:
            if (x1 if x1 < ox1 else ox1) + pad > (x0 if x0 > ox0 else ox0) and \
               (y1 if y1 < oy1 else oy1) + pad > (y0 if y0 > oy0 else oy0):
                return True
        return False

    # First pass: keep labels that are free.
    for k in range(n):
        (x1, y1, x2, y2), text, col = items[k]
        rect = defaults[k]
        if rect[1] < 0 or rect[3] > H or clash(rect, fixed, 2):
            continue
        busy = False
        for j in range(n):
            if j != k and clash(rect, (defaults[j],), 2):
                busy = True
                break
        if not busy:
            placed.append(rect)
            result[k] = (text, anchors[k], y1, col, anchors[k] != x1)
            pending.discard(k)

    for k in range(n):
        if k not in pending:
            continue
        (bx1, by1, bx2, by2), text, col = items[k]
        tw, th = sizes[k]
        lh = th + 6
        lw = tw + 6
        ax = anchors[k]
        step_y = lh + 2
        reserved = [defaults[j] for j in pending if j != k]
        chosen = None
        best = None
        cands = [(ax, by1)]
        for s_ in range(1, 16):
            cands.append((ax, by1 - s_ * step_y))
        for s_ in range(1, 14):
            dx = s_ * 24
            for cx in (ax + dx, ax - dx):
                cands.append((cx, by1))
                cands.append((cx, by1 - step_y))
                cands.append((cx, by1 - 2 * step_y))
        if radar is not None:
            cands.append((radar[0] - lw - 3, by1))
            cands.append((ax, radar[1] - 3))
            cands.append((radar[0] - lw - 3, radar[1] - 3))
        cands.append((ax, by2 + lh + 2))
        cands.append((ax, by1 + lh + 8))
        for s_ in range(1, 6):
            cands.append((ax, by2 + lh + 2 + s_ * step_y))
        for cx, cy in cands:
            if cx + lw > W:
                cx = W - lw
            elif cx < 0:
                cx = 0
            y0 = cy - th - 6
            if y0 < 0:
                y0 = 0
            rect = (cx, y0, cx + lw, y0 + lh)
            if cx < 0 or cx + lw > W or y0 + lh > H:
                continue
            if clash(rect, fixed, 2) or clash(rect, placed, 2) or clash(rect, reserved, 2):
                cost = 0
                if clash(rect, fixed, 0):
                    cost += 1000
                if clash(rect, placed, 0):
                    cost += 10
                if best is None or cost < best[0]:
                    best = (cost, cx, cy, rect)
                continue
            chosen = (cx, cy, rect)
            break
        if chosen is None:
            if best is not None:
                chosen = (best[1], best[2], best[3])
            else:
                chosen = (ax, by1, defaults[k])
        placed.append(chosen[2])
        result[k] = (text, chosen[0], chosen[1], col, (chosen[0], chosen[1]) != (bx1, by1))
        pending.discard(k)
    return result


_LAST_LABEL_SPOTS = []


def draw_player_overlays(img, items, ball=None):
    """Draw boxes, then every player label (moved apart when labels, the ball ring or the radar would cover it), then the ball marker last."""
    for (x1, y1, x2, y2), text, col in items:
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
    global _LAST_LABEL_SPOTS
    spots = place_labels(img, items, ball)
    _LAST_LABEL_SPOTS = spots
    for ((x1, y1, x2, y2), text, col), (t, lx, ly, c, moved) in zip(items, spots):
        if moved:
            rect = _label_rect(t, lx, ly)
            ax = min(max(x1, rect[0]), rect[2])
            ay = rect[3] if rect[3] <= y1 else rect[1]
            cv2.line(img, (x1, y1), (ax, ay), col, 1, cv2.LINE_AA)
        badge(img, t, lx, ly, c)
    if ball is not None:
        x, y = int(round(ball[0])), int(round(ball[1]))
        cv2.circle(img, (x, y), 13, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(img, (x, y), 13, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(img, (x, y), 3, (0, 255, 255), -1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--teams", default=None, help="teams.json from adaptive_kit_v3.py (per-box labels aligned with --tracks)")
    ap.add_argument("--ball", default=None, help="ball detections JSON")
    ap.add_argument("--homography", "--pitch-H", dest="homography", default=None, help="optional pitch_H.npz for turf-pinned ball trails")
    ap.add_argument("--player-profiles", "--player_profiles", dest="player_profiles", default=None,
                    help="optional player_profiles.json for verified jersey/name badges")
    ap.add_argument("--stats-json", "--stats_json", dest="stats_json", default=None,
                    help="optional match_stats.json for live cumulative stats HUD")
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-size", default="1280x720", help="output WxH (e.g. 1280x720 or 1920x1080)")
    ap.add_argument("--preset", default="slow", help="ffmpeg libx264 preset")
    ap.add_argument("--crf", type=int, default=22, help="ffmpeg libx264 crf")
    ap.add_argument("--keep-audio", action="store_true", help="preserve original audio track from --video")
    ap.add_argument("--start", type=int, default=0, help="first video frame to render")
    ap.add_argument("--end", type=int, default=-1, help="last video frame to render (inclusive, -1 = end)")
    ap.add_argument("--min_conf", type=float, default=0.30)
    ap.add_argument("--title", default="Field hockey tracking")
    ap.add_argument("--max_trail_speed", type=float, default=85.0, help="max ball speed (px/frame) fallback to connect trail segments")
    ap.add_argument("--max_trail_speed_yd", type=float, default=55.0, help="max ball speed (yd/s) when homography is provided")
    safe_output.add_cli_args(ap)
    ap.add_argument("--label-layout", default=None, help="write label positions to this JSON file (default: <out>.labels.json)")
    a = ap.parse_args()
    safe_output.configure_cli(a, [getattr(a, 'out', None)])

    out_w, out_h = [int(v) for v in a.out_size.lower().split("x")]

    T = json.load(open(a.tracks))
    tracks = {f["win_frame"]: f["tracks"] for f in T["frames"]}
    team_rows = None
    if a.teams:
        team_rows = {f["win_frame"]: row for f, row in zip(T["frames"], json.load(open(a.teams))["teams"])}
    ball = {}
    if a.ball:
        ball = {d["frame"]: d for d in json.load(open(a.ball))["frames"] if d.get("ball")}
    homography = load_homography(a.homography) if a.homography else None
    profiles_map = None
    if a.player_profiles:
        raw_prof = json.load(open(a.player_profiles))
        profiles_map = raw_prof.get("tracks", raw_prof) if isinstance(raw_prof, dict) else {}
    stats_data = json.load(open(a.stats_json)) if a.stats_json else None
    team_a_label = stats_data.get("labels", {}).get("A", "Team A") if isinstance(stats_data, dict) else "Team A"
    team_b_label = stats_data.get("labels", {}).get("B", "Team B") if isinstance(stats_data, dict) else "Team B"

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ff_cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
              "-s", f"{out_w}x{out_h}", "-r", f"{fps}", "-i", "-"]
    if a.keep_audio and a.start == 0 and a.end < 0:
        ff_cmd += ["-i", a.video, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy", "-shortest"]
    ff_cmd += ["-c:v", "libx264", "-preset", a.preset, "-pix_fmt", "yuv420p",
               "-crf", str(a.crf), "-movflags", "+faststart", a.out]
    safe_output.cli_check(a.out)
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)

    hist = collections.deque(maxlen=13)
    i = 0; npl = []; bdet = 0; nfr = 0
    label_layout = {}
    layout_size = None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if a.end >= 0 and i > a.end:
            break
        b = ball.get(i)
        if b:
            hist.append((i, b["ball"][0], b["ball"][1]))
        if i >= a.start:
            nfr += 1
            img = f.copy()
            h_img, w_img = img.shape[:2]
            pts = [h for h in hist if i - h[0] <= 12]
            segs = compute_trail_segments(
                pts,
                current_frame=i,
                homography=homography,
                max_trail_speed=a.max_trail_speed,
                max_trail_speed_yd=a.max_trail_speed_yd,
                fps=fps,
                frame_bounds=(w_img, h_img),
            )
            for p1, p2, age in segs:
                al = max(0.15, 1 - age / 13)
                col = tuple(int(c * al) for c in (0, 230, 255))
                cv2.line(img, (int(round(p1[0])), int(round(p1[1]))),
                         (int(round(p2[0])), int(round(p2[1]))), col, 2, cv2.LINE_AA)
            rows = tracks.get(i, [])
            players = [(j, t) for j, t in enumerate(rows) if t.get("conf", 1) >= a.min_conf]
            npl.append(len(players))
            items = []
            for j, t in players:
                if team_rows is not None and i in team_rows and j < len(team_rows[i]):
                    team = team_rows[i][j]
                else:
                    team = t.get("team", "B")
                col = TEAMCOL.get(team, (245, 245, 245))
                x1, y1, x2, y2 = [int(round(v)) for v in t["bbox"]]
                prof = resolve_track_profile(t, team, profiles_map)
                items.append(((x1, y1, x2, y2), format_badge_text(team, t["track_id"], profile=prof, show_team_suffix=(profiles_map is not None), umpire_label=t.get("umpire_label")), col))
            if b:
                bdet += 1
            draw_player_overlays(img, items, b["ball"] if b else None)
            layout_size = [w_img, h_img]
            label_layout[str(i)] = [
                [players[k][1]["track_id"], *_label_rect(sp[0], sp[1], sp[2]), sp[0]]
                for k, sp in enumerate(_LAST_LABEL_SPOTS)
            ]
            hud = f"{a.title} | Players: {len(players)}" + (f" | Ball: {'detected' if b else '--'}" if a.ball else "")
            (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 1)
            ov = img.copy(); cv2.rectangle(ov, (8, 8), (8 + tw + 16, 8 + th + 14), (0, 0, 0), -1)
            cv2.addWeighted(ov, 0.6, img, 0.4, 0, img)
            cv2.putText(img, hud, (16, 8 + th + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
            if stats_data is not None:
                fstats = get_frame_stats(stats_data, i)
                draw_stats_hud(img, fstats, team_a_label=team_a_label, team_b_label=team_b_label)
            if (w_img, h_img) != (out_w, out_h):
                out_frame = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
            else:
                out_frame = img
            ff.stdin.write(out_frame.tobytes())
        i += 1
    ff.stdin.close(); ff.wait(); cap.release()
    if a.label_layout != "none":
        layout_path = a.label_layout or (a.out + ".labels.json")
        with safe_output.cli_open(layout_path, "w") as lf:
            json.dump(dict(version=1, source_size=layout_size, frames=label_layout), lf, separators=(",", ":"))
    stats = dict(frames=nfr, avg_players=round(float(np.mean(npl)), 2) if npl else 0.0)
    if a.ball:
        stats.update(ball_detected_frames=bdet, ball_rate_pct=round(100 * bdet / max(1, nfr), 1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
