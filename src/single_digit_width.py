"""Single-digit geometry, including a height-relative fallback for narrow boxes.

The original check judges digit width against the player box width. A narrow box
inflates that ratio and rejects a correct single digit. The fallback judges digit
width against box height, and only for a piece the original check does not name.
Spacing on the original reads is left unchanged, so a piece that already has two
strong width-passing reads is not reopened.
"""
from collections import defaultdict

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
    if choose(rows) is not None:
        return None
    if current_strong_count(rows) >= 2:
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
