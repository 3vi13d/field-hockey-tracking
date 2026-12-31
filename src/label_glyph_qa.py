"""Verify that every character of every roster name is drawn by the renderer."""
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
RULE = "FAIL if any character of a roster name label is missing or damaged, alone or with a later overlapping player box"


def _load_renderer(path):
    path = Path(path).resolve()
    saved = list(sys.path)
    try:
        sys.path.insert(0, str(path.parent))
        spec = importlib.util.spec_from_file_location("label_glyph_renderer", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = saved


def collect_labels(root, profiles_map, tracks=None):
    labels = {}

    def add(team, num, name):
        if not name:
            return
        team = team if team in ("A", "B", "gk", "other") else "A"
        if num is None:
            text = str(name)
        elif team == "gk":
            text = f"GK #{num} {name}"
        else:
            text = f"#{num} {name}"
        labels[(text, team)] = (team, num, str(name))

    roster_path = Path(root) / "_pipeline" / "varsity_home_roster.json"
    sources = []
    if roster_path.is_file():
        with open(roster_path) as f:
            roster = json.load(f)
        sources.append(str(roster_path))
        for num, p in roster["players"].items():
            name = " ".join(str(p.get(k) or "").strip() for k in ("first_name", "last_name")).strip()
            if not name:
                raise ValueError(f"roster player {num} has no name")
            add("A", str(num), name)
        for p in roster.get("goalkeepers", []):
            name = " ".join(str(p.get(k) or "").strip() for k in ("first_name", "last_name")).strip()
            if not name:
                raise ValueError("roster goalkeeper has no name")
            add("gk" if p.get("jersey") is not None else "A", p.get("jersey"), name)

    values = profiles_map.values() if isinstance(profiles_map, dict) else (profiles_map or [])
    if profiles_map:
        sources.append("player profiles")
    for p in values:
        if isinstance(p, dict):
            add(p.get("team"), p.get("jersey_number"), p.get("player_name"))

    seen = set()
    for frame in (tracks or {}).get("frames", []):
        for t in frame.get("tracks", []):
            p = t.get("roster_profile")
            if t.get("roster_confirmed") and isinstance(p, dict):
                key = (p.get("team"), str(p.get("jersey_number")), p.get("player_name"))
                if key not in seen:
                    seen.add(key)
                    add(p.get("team"), p.get("jersey_number"), p.get("player_name"))
    return labels, sources


def _glyphs(text, x, baseline, shape):
    """Locate each character from prefixes, since individual character widths do not sum to the string width."""
    def draw(s, ox=x):
        im = np.zeros(shape, np.uint8)
        if s:
            cv2.putText(im, s, (ox, baseline), FONT, 0.5, 255, 1, cv2.LINE_AA)
        return im

    out = []
    prev = np.zeros(shape, np.uint8)
    last = x - 2
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        cur = draw(text[:i + 1])
        g = draw(ch)
        ys, xs = np.where(g > 0)
        if not len(xs):
            out.append((i, ch, None))
            prev = cur
            continue
        crop = g[:, xs.min():xs.max() + 1]
        width = crop.shape[1]
        diff = np.maximum(cur.astype(np.int16) - prev.astype(np.int16), 0)
        best = None
        end = min(shape[1] - width, x + cv2.getTextSize(text[:i + 1], FONT, 0.5, 1)[0][0] + 3)
        for st in range(max(0, last + 1), end + 1):
            c = cur[:, st:st + width].astype(np.int16)
            d = diff[:, st:st + width]
            ci = crop.astype(np.int16)
            score = float(np.abs(c - ci)[crop > 80].sum() + np.maximum(ci - d, 0).sum() * 0.5)
            if best is None or score < best[0]:
                best = (score, st)
        if best is None:
            out.append((i, ch, None))
        else:
            last = best[1]
            m = np.zeros(shape, np.uint8)
            m[:, last:last + width] = crop
            out.append((i, ch, m))
        prev = cur
    return out


def check_label_glyphs(renderer_path, root, profiles_map, tracks=None):
    if not renderer_path or not Path(renderer_path).is_file():
        return dict(status="FAIL", reason="renderer source missing or not given", rule=RULE)
    try:
        renderer = _load_renderer(renderer_path)
        labels, sources = collect_labels(root, profiles_map, tracks)
        if not labels:
            return dict(status="FAIL", reason="no roster names to check", rule=RULE)
        failures = []
        characters = 0
        for (text, team), (_, num, name) in labels.items():
            col = renderer.TEAMCOL[team]
            if num is not None:
                formatted = renderer.format_badge_text(
                    team, 0, profile=dict(jersey_number=num, player_name=name, team=team))
                if formatted != text:
                    failures.append(dict(label=text, problem=f"renderer formatted the label as {formatted!r}"))
            (tw, th), _ = cv2.getTextSize(text, FONT, 0.5, 1)
            x, y = 300, 120
            y0 = y - th - 6
            baseline = y0 + th + 3
            shape = (220, x + tw + 60)
            lum = 0.114 * col[0] + 0.587 * col[1] + 0.299 * col[2]
            fg = np.array((0, 0, 0) if lum > 140 else (255, 255, 255), dtype=float)
            bg = np.array(col, dtype=float)
            vector = fg - bg
            ref = np.zeros(shape, np.uint8)
            cv2.putText(ref, text, (x + 3, baseline), FONT, 0.5, 255, 1, cv2.LINE_AA)
            glyphs = _glyphs(text, x + 3, baseline, shape)

            item = ((x, y, x + 60, y + 60), text, col)
            scenes = [("alone", [item], None)]
            # Later boxes start to the left, so their own labels cannot cover this one.
            horizontal = ((10, 20, x + tw + 20, baseline - 5), "#99", col)
            scenes.append(("later box across the label", [item, horizontal], None))
            vertical = [item]
            for _, _, m in glyphs:
                if m is not None:
                    cols = np.where((m >= 100).any(axis=0))[0]
                    if len(cols):
                        cx = int(cols[len(cols) // 2])
                        vertical.append((((10, 20, cx, baseline - 4)), "#99", col))
            scenes.append(("later boxes across each character", vertical, None))
            scenes.append(("ball", [item], (x + tw // 2, baseline - 5)))

            layer = getattr(renderer, "draw_player_overlays", None)
            for scene, items, ball in scenes:
                img = np.zeros(shape + (3,), np.uint8)
                if layer is not None:
                    layer(img, items, ball)
                    placer = getattr(renderer, "place_labels", None)
                    if placer is not None:
                        # The renderer may move the label to keep it clear of the ball or another label.
                        # Check the characters where the label is actually drawn.
                        spot = placer(img, items, ball)[0]
                        dx, dy = spot[1] - x, spot[2] - y
                        if dx or dy:
                            ref = np.zeros(shape, np.uint8)
                            cv2.putText(ref, text, (x + 3 + dx, baseline + dy), FONT, 0.5, 255, 1, cv2.LINE_AA)
                            glyphs = _glyphs(text, x + 3 + dx, baseline + dy, shape)
                else:
                    # The earlier renderer interleaved each box with its label.
                    for box, label, c in items:
                        cv2.rectangle(img, box[:2], box[2:], c, 2, cv2.LINE_AA)
                        renderer.badge(img, label, box[0], box[1], c)
                    if ball is not None:
                        cv2.circle(img, ball, 13, (0, 0, 0), 4, cv2.LINE_AA)
                        cv2.circle(img, ball, 13, (0, 255, 255), 2, cv2.LINE_AA)
                ink = ((img.astype(float) - bg) * vector).sum(axis=2) / float((vector * vector).sum())
                missing = []
                for i, ch, m in glyphs:
                    mask = np.zeros(shape, bool) if m is None else (m >= 100)
                    if not mask.any():
                        missing.append(f"{i}:{ch}")
                        continue
                    expected = np.maximum(0, ref[mask].astype(float) / 255.0)
                    actual = np.clip(ink[mask], 0, 1)
                    good = actual >= expected * 0.6
                    if good.mean() < 0.85:
                        missing.append(f"{i}:{ch}")
                if missing:
                    failures.append(dict(label=text, scene=scene, missing_characters=missing))
            characters += len(glyphs)
        res = dict(status="FAIL" if failures else "PASS", labels=len(labels), characters=characters,
                   failures=failures[:100], failure_count=len(failures), sources=sources,
                   renderer=str(renderer_path), rule=RULE)
        if failures:
            first = failures[0]
            res["reason"] = f"{len(failures)} label renderings failed; first: {first}"
        return res
    except Exception as e:
        return dict(status="FAIL", reason=f"label glyph check failed: {type(e).__name__}: {e}", rule=RULE)
