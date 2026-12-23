"""Scoreboard OCR for broadcast field hockey film (100% local).

Samples frames from a video at a fixed interval, reads the scorebug overlay with
RapidOCR (ONNX Runtime, CPU), parses team codes, scores, period and game clock,
then applies temporal debouncing so single-sample OCR glitches cannot create
fake goals. When no stable scorebug is found (for example a camera-only film),
the result reports scoreboard_present: false instead of guessing.

Nothing in this module calls an external service.

Optional dependency: rapidocr-onnxruntime (imported only when OCR runs).
"""
from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Candidate scorebug regions as fractions of (x0, y0, x1, y1) of the frame.
CANDIDATE_ROIS: Dict[str, Tuple[float, float, float, float]] = {
    "top_left": (0.0, 0.0, 0.34, 0.26),
    "top_right": (0.66, 0.0, 1.0, 0.26),
    "top_bar": (0.25, 0.0, 0.75, 0.18),
    "bottom_bar": (0.0, 0.84, 1.0, 1.0),
    "bottom_left": (0.0, 0.80, 0.40, 1.0),
    "bottom_right": (0.60, 0.80, 1.0, 1.0),
}

PERIOD_RE = re.compile(
    r"^(?:(1ST|2ND|3RD|4TH|FIRST|SECOND|THIRD|FOURTH)|Q([1-4])|([1-4])Q|"
    r"(HT|HALF|HALFTIME|OT|OVERTIME|FT|FINAL|SO|END))$"
)
CLOCK_RE = re.compile(r"^(\d{1,2})[:.](\d{2})$")
SCORE_RE = re.compile(r"^\d{1,2}$")
TEAM_RE = re.compile(r"^[A-Z][A-Z0-9&.]{1,5}$")
NON_TEAM_WORDS = {
    "THE", "AND", "LIVE", "HOME", "AWAY", "GOAL", "VS", "PERIOD", "HALF",
    "QTR", "TIME", "SCORE", "SHOT", "SHOTS", "FOULS", "PC",
}
# Common OCR confusions for digits on stylised scoreboard fonts.
DIGIT_FIXES = str.maketrans({"O": "0", "o": "0", "D": "0", "I": "1", "l": "1",
                             "|": "1", "S": "5", "B": "8", "Z": "2"})


@dataclass
class TextBox:
    text: str
    conf: float
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def h(self) -> float:
        return self.y1 - self.y0


@dataclass
class ScoreboardSample:
    t: float
    valid: bool
    teams: Optional[Tuple[str, str]] = None
    scores: Optional[Tuple[Optional[int], Optional[int]]] = None
    period: Optional[str] = None
    clock: Optional[str] = None
    roi: Optional[str] = None
    score_sources: Tuple[Optional[str], Optional[str]] = (None, None)

    def to_dict(self) -> dict:
        return {
            "t": round(self.t, 2),
            "valid": self.valid,
            "teams": list(self.teams) if self.teams else None,
            "scores": list(self.scores) if self.scores else None,
            "period": self.period,
            "clock": self.clock,
            "score_sources": list(self.score_sources),
        }


def normalize_period(text: str) -> Optional[str]:
    t = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    t = {"LST": "1ST", "IST": "1ST", "ZND": "2ND"}.get(t, t)
    m = PERIOD_RE.match(t)
    if not m:
        return None
    if m.group(1):
        word = m.group(1)
        return {"FIRST": "1ST", "SECOND": "2ND", "THIRD": "3RD",
                "FOURTH": "4TH"}.get(word, word)
    if m.group(2):
        return "Q" + m.group(2)
    if m.group(3):
        return "Q" + m.group(3)
    return m.group(4)


def normalize_clock(text: str) -> Optional[str]:
    m = CLOCK_RE.match(text.strip())
    if not m:
        return None
    mm, ss = int(m.group(1)), int(m.group(2))
    if ss > 59:
        return None
    return "%02d:%02d" % (mm, ss)


def parse_score_text(text: str) -> Optional[int]:
    t = text.strip()
    if SCORE_RE.match(t):
        return int(t)
    if len(t) == 1 and t in "OoDIl|SBZ":
        fixed = t.translate(DIGIT_FIXES)
        if SCORE_RE.match(fixed):
            return int(fixed)
    return None


def _is_team_code(text: str) -> bool:
    t = text.strip().upper()
    if not TEAM_RE.match(t) or t in NON_TEAM_WORDS:
        return False
    if normalize_period(t) or parse_score_text(t) is not None:
        return False
    return sum(ch.isalpha() for ch in t) >= 2


class LocalOCR:
    """Thin wrapper around RapidOCR returning TextBox objects."""

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR  # local ONNX models

        self._ocr = RapidOCR()

    def read(self, img: np.ndarray, scale: float = 2.0) -> List[TextBox]:
        if img.size == 0:
            return []
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_CUBIC)
        res, _ = self._ocr(img)
        boxes: List[TextBox] = []
        for item in res or []:
            pts, text, conf = item[0], item[1], float(item[2])
            xs = [p[0] / scale for p in pts]
            ys = [p[1] / scale for p in pts]
            boxes.append(TextBox(str(text), conf, min(xs), min(ys),
                                 max(xs), max(ys)))
        return boxes


def crop_roi(frame: np.ndarray, roi: Tuple[float, float, float, float]):
    h, w = frame.shape[:2]
    x0, y0 = int(roi[0] * w), int(roi[1] * h)
    x1, y1 = int(roi[2] * w), int(roi[3] * h)
    return frame[y0:y1, x0:x1]


@dataclass
class Layout:
    """Geometry of a detected scorebug, in pixels of the ROI crop."""
    roi_name: str
    roi: Tuple[float, float, float, float]
    teams: Tuple[str, str]
    team_boxes: Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]]
    score_cells: List[Optional[Tuple[int, int, int, int]]] = field(default_factory=lambda: [None, None])


def _find_team_pair(boxes: Sequence[TextBox]) -> Optional[Tuple[TextBox, TextBox]]:
    teams = [b for b in boxes if _is_team_code(b.text) and b.conf >= 0.6]
    best = None
    for i, a in enumerate(teams):
        for b in teams[i + 1:]:
            same_row = abs(a.cy - b.cy) <= max(a.h, b.h) * 0.8
            if not same_row or a.text.strip().upper() == b.text.strip().upper():
                continue
            left, right = (a, b) if a.cx < b.cx else (b, a)
            if right.cx - left.cx < max(a.h, b.h):
                continue
            score = left.conf + right.conf
            if best is None or score > best[0]:
                best = (score, left, right)
    if best is None:
        return None
    return best[1], best[2]


def detect_layout(ocr: LocalOCR, frame: np.ndarray,
                  rois: Dict[str, Tuple[float, float, float, float]]) -> Optional[Layout]:
    """Look for a scorebug: two team codes on one row plus a period or scores."""
    for name, roi in rois.items():
        crop = crop_roi(frame, roi)
        boxes = ocr.read(crop)
        pair = _find_team_pair(boxes)
        if pair is None:
            continue
        has_period = any(normalize_period(b.text) for b in boxes)
        has_score = any(parse_score_text(b.text) is not None for b in boxes)
        if not (has_period or has_score):
            continue
        return Layout(
            roi_name=name, roi=tuple(roi),
            teams=(pair[0].text.strip().upper(), pair[1].text.strip().upper()),
            team_boxes=tuple((b.x0, b.y0, b.x1, b.y1) for b in pair),
        )
    return None


def _score_band(layout: Layout) -> Tuple[float, float, float, float]:
    """Span between the outer edges of the team codes, from just above the
    team row down to a few text heights below it (covers scores above or
    below the codes)."""
    (lx0, ly0, lx1, ly1), (rx0, ry0, rx1, ry1) = layout.team_boxes
    th = max(ly1 - ly0, ry1 - ry0)
    return lx0 - th, min(ly0, ry0) - 0.5 * th, rx1 + th, max(ly1, ry1) + 4.0 * th


def _digit_boxes(boxes: Sequence[TextBox], layout: Layout):
    bx0, by0, bx1, by1 = _score_band(layout)
    (lx0, ly0, lx1, ly1), (rx0, ry0, rx1, ry1) = layout.team_boxes
    mid_x = ((lx0 + lx1) / 2.0 + (rx0 + rx1) / 2.0) / 2.0
    out = {0: [], 1: []}
    for b in boxes:
        val = parse_score_text(b.text)
        if val is None:
            continue
        if not (bx0 <= b.cx <= bx1 and by0 <= b.cy <= by1):
            continue
        side = 0 if b.cx < mid_x else 1
        out[side].append((b, val))
    return out


def parse_boxes(boxes: Sequence[TextBox], layout: Layout, t: float) -> ScoreboardSample:
    """Parse one OCR result against a known layout."""
    found_teams = {b.text.strip().upper() for b in boxes if _is_team_code(b.text)}
    teams_seen = sum(1 for tm in layout.teams if tm in found_teams)

    period = None
    clock = None
    for b in boxes:
        p = normalize_period(b.text)
        if p and period is None:
            period = p
        c = normalize_clock(b.text)
        if c and clock is None:
            clock = c

    digits = _digit_boxes(boxes, layout)
    scores: List[Optional[int]] = [None, None]
    sources: List[Optional[str]] = [None, None]
    for side in (0, 1):
        if digits[side]:
            b, val = max(digits[side], key=lambda d: d[0].conf)
            scores[side] = val
            sources[side] = "layout"
    sample = ScoreboardSample(t=t, valid=teams_seen == 2, roi=layout.roi_name,
                              period=period, clock=clock)
    sample.teams = layout.teams
    sample.scores = (scores[0], scores[1])
    sample.score_sources = (sources[0], sources[1])
    return sample


def _read_cell(ocr: LocalOCR, crop: np.ndarray, cell: Tuple[int, int, int, int]) -> Optional[int]:
    """Read a single score digit cell. Isolated digits are easy for the
    detector to miss, so a few scale and padding variants are tried and the
    first confident digit wins."""
    x0, y0, x1, y1 = cell
    h, w = crop.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    d = crop[y0:y1, x0:x1]
    for scale, pad in ((2, 60), (3, 60), (2, 30), (3, 30)):
        dd = cv2.resize(d, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        dd = cv2.copyMakeBorder(dd, pad, pad, 2 * pad, 2 * pad, cv2.BORDER_REPLICATE)
        vals = []
        for b in ocr.read(dd, scale=1.0):
            v = parse_score_text(b.text)
            if v is not None and b.conf >= 0.5:
                vals.append((b.conf, v))
        if vals:
            return max(vals)[1]
    return None


def _learn_cells(layout: Layout, observations) -> None:
    """Learn digit cell rectangles per side from frames where layout OCR read them."""
    (lx0, ly0, lx1, ly1), (rx0, ry0, rx1, ry1) = layout.team_boxes
    th = max(ly1 - ly0, ry1 - ry0)
    for side in (0, 1):
        obs = observations[side]
        if obs:
            arr = np.array(obs, dtype=float)
            x0, y0, x1, y1 = np.median(arr, axis=0)
            padx, pady = 0.9 * th, 0.35 * th
            layout.score_cells[side] = (int(x0 - padx), int(y0 - pady),
                                        int(x1 + padx), int(y1 + pady))


def iter_samples(video_path: str, interval: float = 2.0,
                 start: float = 0.0, end: Optional[float] = None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError("cannot open video: %s" % video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration = n / fps if fps else 0.0
    t = start
    stop = duration if end is None else min(end, duration)
    try:
        while t < stop - 1e-6:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok:
                break
            yield t, frame
            t += interval
    finally:
        cap.release()


def video_info(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    info = {
        "fps": round(fps, 3),
        "frames": int(n),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "duration_s": round(n / fps, 3) if fps else None,
    }
    cap.release()
    return info


def extract_scoreboard(video_path: str, interval: float = 2.0,
                       roi: Optional[Tuple[float, float, float, float]] = None,
                       min_visible_fraction: float = 0.5,
                       probe_frames: int = 8) -> dict:
    """Run scoreboard OCR over a video and return samples plus presence info."""
    t0 = time.time()
    ocr = LocalOCR()
    rois = {"custom": tuple(roi)} if roi else CANDIDATE_ROIS
    info = video_info(video_path)
    frames = list(iter_samples(video_path, interval))

    # 1. Find the scorebug layout on evenly spaced probe frames.
    layout: Optional[Layout] = None
    votes: Counter = Counter()
    found: Dict[str, Layout] = {}
    if frames:
        idx = np.linspace(0, len(frames) - 1, min(probe_frames, len(frames))).astype(int)
        for i in sorted(set(idx.tolist())):
            lay = detect_layout(ocr, frames[i][1], rois)
            if lay:
                key = lay.roi_name + "|" + "/".join(lay.teams)
                votes[key] += 1
                found.setdefault(key, lay)
    if votes:
        key, _ = votes.most_common(1)[0]
        layout = found[key]

    samples: List[ScoreboardSample] = []
    if layout is not None:
        observations = [[], []]
        crops: List[np.ndarray] = []
        # 2. OCR the scorebug ROI on every sampled frame.
        for t, frame in frames:
            crop = crop_roi(frame, layout.roi)
            crops.append(crop)
            boxes = ocr.read(crop)
            s = parse_boxes(boxes, layout, t)
            samples.append(s)
            digits = _digit_boxes(boxes, layout)
            for side in (0, 1):
                for b, v in digits[side]:
                    if s.scores[side] == v:
                        observations[side].append((b.x0, b.y0, b.x1, b.y1))
        _learn_cells(layout, observations)
        # 3. Digit-cell fallback for sides the layout OCR missed.
        for s, crop in zip(samples, crops):
            if not s.valid:
                continue
            scores = list(s.scores)
            sources = list(s.score_sources)
            for side in (0, 1):
                if scores[side] is None and layout.score_cells[side] is not None:
                    v = _read_cell(ocr, crop, layout.score_cells[side])
                    if v is not None:
                        scores[side] = v
                        sources[side] = "cell"
            s.scores = (scores[0], scores[1])
            s.score_sources = (sources[0], sources[1])
    else:
        for t, _ in frames:
            samples.append(ScoreboardSample(t=t, valid=False))

    n = len(samples)
    visible = sum(1 for s in samples if s.valid)
    complete = sum(1 for s in samples if s.valid and s.scores and None not in s.scores)
    visible_fraction = visible / n if n else 0.0
    present = layout is not None and visible_fraction >= min_visible_fraction and complete >= 3
    return {
        "video": info,
        "interval_s": interval,
        "samples": samples,
        "scoreboard_present": bool(present),
        "layout": None if layout is None else {
            "roi": layout.roi_name,
            "roi_fraction": list(layout.roi),
            "teams": list(layout.teams),
            "score_cells": [list(c) if c else None for c in layout.score_cells],
        },
        "samples_total": n,
        "samples_scorebug_visible": visible,
        "samples_complete_scores": complete,
        "visible_fraction": round(visible_fraction, 3),
        "runtime_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Temporal debouncing and goal events
# ---------------------------------------------------------------------------

def debounce_scores(samples: Sequence[ScoreboardSample], hold: int = 3,
                    teams: Optional[Tuple[str, str]] = None) -> dict:
    """Confirm score changes only when a new score holds for at least
    hold consecutive complete readings. Returns the confirmed timeline, goal
    events, corrections and rejected glitches."""
    timeline: List[dict] = []
    goals: List[dict] = []
    corrections: List[dict] = []
    glitches: List[dict] = []

    confirmed: Optional[Tuple[int, int]] = None
    pending: Optional[Tuple[int, int]] = None
    pending_count = 0
    pending_first: Optional[ScoreboardSample] = None
    pending_last: Optional[ScoreboardSample] = None
    last_period: Optional[str] = None

    def close_pending_as_glitch() -> None:
        nonlocal pending, pending_count, pending_first, pending_last
        if pending is not None and pending_count < hold:
            glitches.append({
                "t_start": round(pending_first.t, 2),
                "t_end": round(pending_last.t, 2),
                "scores": list(pending),
                "samples": pending_count,
                "confirmed_scores": list(confirmed) if confirmed else None,
            })
        pending, pending_count, pending_first, pending_last = None, 0, None, None

    for s in samples:
        if s.period:
            last_period = s.period
        if not s.valid or s.scores is None or None in s.scores:
            continue
        reading = (int(s.scores[0]), int(s.scores[1]))

        if confirmed is None:
            if pending == reading:
                pending_count += 1
                pending_last = s
            else:
                close_pending_as_glitch()
                pending, pending_count, pending_first, pending_last = reading, 1, s, s
            if pending_count >= hold:
                confirmed = reading
                timeline.append({"t": round(pending_first.t, 2), "scores": list(confirmed),
                                 "period": last_period, "event": "initial"})
                pending, pending_count = None, 0
            continue

        if reading == confirmed:
            close_pending_as_glitch()
            continue
        if pending == reading:
            pending_count += 1
            pending_last = s
        else:
            close_pending_as_glitch()
            pending, pending_count, pending_first, pending_last = reading, 1, s, s
        if pending_count >= hold:
            new = reading
            t_change = round(pending_first.t, 2)
            deltas = [new[0] - confirmed[0], new[1] - confirmed[1]]
            names = list(teams) if teams else ["left", "right"]
            if all(d >= 0 for d in deltas) and sum(deltas) > 0:
                for side in (0, 1):
                    for _ in range(deltas[side]):
                        goals.append({
                            "type": "goal",
                            "t": t_change,
                            "team": names[side],
                            "side": "left" if side == 0 else "right",
                            "score_before": list(confirmed),
                            "score_after": list(new),
                            "period": pending_first.period or last_period,
                            "clock": pending_first.clock,
                            "source": "scoreboard",
                        })
                timeline.append({"t": t_change, "scores": list(new),
                                 "period": pending_first.period or last_period, "event": "goal"})
            else:
                corrections.append({"t": t_change, "from": list(confirmed), "to": list(new)})
                timeline.append({"t": t_change, "scores": list(new),
                                 "period": pending_first.period or last_period, "event": "correction"})
            confirmed = new
            pending, pending_count = None, 0
    close_pending_as_glitch()
    return {
        "final_scores": list(confirmed) if confirmed else None,
        "timeline": timeline,
        "goals": goals,
        "corrections": corrections,
        "rejected_glitches": glitches,
    }


# ---------------------------------------------------------------------------
# Rates
# ---------------------------------------------------------------------------

def _pct(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or den <= 0:
        return None
    return round(100.0 * num / den, 1)


def _per60(count: Optional[float], minutes: Optional[float]) -> Optional[float]:
    if count is None or not minutes or minutes <= 0:
        return None
    return round(count * 60.0 / minutes, 2)


def compute_team_rates(goals_for: Optional[int], goals_against: Optional[int],
                       minutes: Optional[float], shots: Optional[int] = None,
                       shots_on_goal_against: Optional[int] = None,
                       saves: Optional[int] = None,
                       pc_for: Optional[int] = None, pc_goals_for: Optional[int] = None,
                       pc_against: Optional[int] = None,
                       pc_goals_against: Optional[int] = None) -> dict:
    """Normalized rates for one team. Unknown inputs stay None and the rates
    that depend on them are None as well."""
    scoring_avg = _per60(goals_for, minutes)
    gaa = _per60(goals_against, minutes)
    margin = round(scoring_avg - gaa, 2) if scoring_avg is not None and gaa is not None else None
    if saves is None and shots_on_goal_against is not None and goals_against is not None:
        saves = max(shots_on_goal_against - goals_against, 0)
    save_pct = None
    if saves is not None and goals_against is not None:
        save_pct = _pct(saves, saves + goals_against)
    pc_kill = None
    if pc_against is not None and pc_goals_against is not None and pc_against > 0:
        pc_kill = _pct(pc_against - pc_goals_against, pc_against)
    return {
        "goals_for": goals_for,
        "goals_against": goals_against,
        "minutes_played": minutes,
        "scoring_average": scoring_avg,
        "goals_against_average": gaa,
        "scoring_margin": margin,
        "shutout": (goals_against == 0) if goals_against is not None else None,
        "shots": shots,
        "shot_conversion_pct": _pct(goals_for, shots),
        "saves": saves,
        "save_pct": save_pct,
        "penalty_corners_for": pc_for,
        "pc_conversion_pct": _pct(pc_goals_for, pc_for),
        "penalty_corners_against": pc_against,
        "pc_kill_pct": pc_kill,
    }


def compute_match_rates(teams: Sequence[str], final_scores: Optional[Sequence[int]],
                        minutes: Optional[float], extras: Optional[dict] = None) -> dict:
    """Rates for both sides. extras maps team name to optional counts:
    shots, saves, shots_on_goal_against, pc_for, pc_goals_for."""
    extras = extras or {}
    if final_scores is None or len(teams) < 2:
        return {tm: compute_team_rates(None, None, minutes) for tm in teams}
    out = {}
    for i, tm in enumerate(teams):
        gf, ga = int(final_scores[i]), int(final_scores[1 - i])
        e = extras.get(tm, {}) or {}
        other = extras.get(teams[1 - i], {}) or {}
        out[tm] = compute_team_rates(
            gf, ga, minutes,
            shots=e.get("shots"),
            shots_on_goal_against=e.get("shots_on_goal_against"),
            saves=e.get("saves"),
            pc_for=e.get("pc_for"), pc_goals_for=e.get("pc_goals_for"),
            pc_against=other.get("pc_for"), pc_goals_against=other.get("pc_goals_for"),
        )
    return out
