"""Single-digit geometry, including a height-relative fallback for narrow boxes.

The original check judges digit width against the player box width. A narrow box
inflates that ratio and rejects a correct single digit. The fallback judges digit
width against box height, and only for a piece the original check does not name.
Spacing on the original reads is left unchanged, so a piece that already has two
strong width-passing reads is not reopened.
"""
from collections import defaultdict

import numpy as np

ROSTER_SINGLE = {'1', '2', '3', '4', '5', '6', '8', '9'}
FALLBACK_DIGITS = {'1', '2', '3', '4', '5', '6', '8'}  # #9 is goalkeeper only
HEIGHT_WIDTH_MAX = 0.11
STRONG_CF = 0.95
SPREAD_FRAMES = 15
FALLBACK_MIN_STRONG = 3
CONFLICT_CF = 0.75


def geom_ok(g):
    if not g or g.get('rel_cx') is None or g.get('width_ratio') is None:
        return False
    return 0.22 <= g['rel_cx'] <= 0.78 and g['aspect'] <= 0.82 and g['width_ratio'] <= 0.22


def height_ratio(g):
    if not g or g.get('width_ratio') is None:
        return None
    if g.get('height_ratio') is not None:
        return g['height_ratio']
    box_w = g.get('box_w')
    box_h = g.get('box_h')
    if not box_w or not box_h:
        return None
    return g['width_ratio'] * box_w / box_h


def height_ok(g):
    if geom_ok(g):
        return False
    if not g or g.get('rel_cx') is None:
        return False
    hr = height_ratio(g)
    if hr is None:
        return False
    return 0.22 <= g['rel_cx'] <= 0.78 and g['aspect'] <= 0.82 and hr <= HEIGHT_WIDTH_MAX


def _digit_stats(rows, pred):
    by = defaultdict(list)
    for r in rows:
        by[str(r['digit'])].append(r)
    out = {}
    for d, rs in by.items():
        good = [r for r in rs if pred(r.get('geom'))]
        frames = sorted({r['frame'] for r in good})
        strong = sorted({r['frame'] for r in good if float(r['cf']) >= STRONG_CF})
        spaced = len(frames) >= 2 and frames[-1] - frames[0] >= SPREAD_FRAMES
        out[d] = (frames, strong, spaced)
    return out


def choose(rows):
    ok = []
    for d, (frames, strong, spaced) in _digit_stats(rows, geom_ok).items():
        if d not in ROSTER_SINGLE:
            continue
        if len(strong) >= 2 and not spaced:
            ok.append(d)
    return ok[0] if len(ok) == 1 else None


def current_strong_count(rows):
    best = 0
    for d, (frames, strong, spaced) in _digit_stats(rows, geom_ok).items():
        if d in ROSTER_SINGLE:
            best = max(best, len(strong))
    return best


def two_digit_conflict(digit, track_reads):
    for txt, cf in track_reads:
        s = str(txt)
        if len(s) >= 2 and str(digit) in s and float(cf) >= CONFLICT_CF:
            return True
    return False


def choose_fallback(rows, track_reads=()):
    """Height-relative fallback. Returns a digit or None.

    Used only when choose() found no digit, and only when the original width
    check does not already have two strong reads. Those pieces failed spacing,
    not width, and must stay unnamed by this stage.
    """
    original = _digit_stats(rows, geom_ok)
    accepted = [d for d, (_, strong, spaced) in original.items()
                if d in ROSTER_SINGLE and len(strong) >= 2]
    # Two strong original reads prevent fallback, whether or not the original
    # check named the piece.
    if accepted:
        return None
    ok = []
    for d, (frames, strong, spaced) in _digit_stats(rows, height_ok).items():
        if d not in FALLBACK_DIGITS:
            continue
        if len(strong) >= FALLBACK_MIN_STRONG and spaced:
            if two_digit_conflict(d, track_reads):
                continue
            ok.append(d)
    return ok[0] if len(ok) == 1 else None


def choose_piece(rows, track_reads=()):
    digit = choose(rows)
    if digit is not None:
        return digit
    return choose_fallback(rows, track_reads)


def _contrast(rows):
    """Contrast between the shirt and lower garments, stable under changes in lighting."""
    x = np.asarray(rows, dtype=float).reshape(-1, 3, 3)
    # OpenCV Lab stores chroma centred at zero in these cached samples.
    with np.errstate(invalid="ignore", divide="ignore"):
        light = np.where(np.isfinite(x[:, :, 0]), np.maximum(x[:, :, 0], 1.0), np.nan)
        return np.stack([
            np.log(light[:, 1] / light[:, 0]),
            np.log(light[:, 2] / light[:, 0]),
            (x[:, 2, 1] - x[:, 0, 1]) / 40.0,
            (x[:, 2, 2] - x[:, 0, 2]) / 40.0,
        ], axis=1)


def _median(x):
    if len(x) == 0:
        n = x.shape[1] if len(x.shape) > 1 else 4
        return np.full(n, np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(x, axis=0)


def _distance(x, centre):
    d = (x - centre) ** 2
    ok = np.isfinite(d)
    n = ok.sum(axis=1)
    return np.where(n > 0, np.where(ok, d, 0).sum(axis=1) / np.maximum(n, 1), np.nan)


class FallbackKit:
    """Learn full-kit contrast from named home players and opposition players in this game."""

    def __init__(self, rows, teams, drawn):
        home, away = [], []
        step = max(1, len(rows) // 10000)
        sample = np.asarray(rows)[::step, :2].astype(int).tolist()
        teams_get, drawn_get = teams.get, drawn.get
        for j, (fi, tid) in enumerate(sample):
            i = j * step
            key = (fi, tid)
            team = teams_get(key)
            if team != "A" and team != "B":
                continue
            value = drawn_get(key)
            named = value is not None and (value[0] if isinstance(value, tuple) else value) is not None
            if team == "A" and named:
                home.append(i)
            elif team == "B" and not named:
                away.append(i)
        self.prototypes = None
        if len(home) < 10 or len(away) < 10:
            return
        h = _contrast(np.asarray(rows)[home, 4:13])
        a = _contrast(np.asarray(rows)[away, 4:13])
        ph, pa = _median(h), _median(a)
        if not (np.isfinite(ph).any() and np.isfinite(pa).any()):
            return
        # Use contrast only when this game's two kits differ in contrast.
        home_ok = np.mean(_distance(h, ph) < _distance(h, pa))
        away_ok = np.mean(_distance(a, pa) < _distance(a, ph))
        if min(home_ok, away_ok) >= 0.75:
            self.prototypes = (ph, pa)

    def allows(self, rows):
        x = np.asarray(rows, dtype=float).reshape(-1, 9)
        c = _contrast(x)
        if self.prototypes is not None:
            v = _median(c).reshape(1, -1)
            dh = _distance(v, self.prototypes[0])[0]
            da = _distance(v, self.prototypes[1])[0]
            if np.isfinite(dh) and np.isfinite(da) and da <= dh:
                return False
        return True
