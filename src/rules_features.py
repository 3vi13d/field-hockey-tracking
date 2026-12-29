"""Appearance features for the rules of the game constraint layer.

Each cached row is [frame, track id], the 12 three-band kit features, 12 silhouette values and a
ground value. The silhouette values are head, torso, hip and leg and feet widths over box height,
leg fill, head Lab and side Lab.
"""
import numpy as np
import cv2

KIT = slice(2, 11)
HIP, LEG, HEAD = 16, 17, slice(20, 23)
ROW_LEN = 27


def silhouette(img, bb):
    x1, y1, x2, y2 = [int(round(v)) for v in bb]
    h, w = y2 - y1, x2 - x1
    H, W = img.shape[:2]
    out = [np.nan] * 12
    if h < 24 or w < 8:
        return out
    pad = int(0.15 * h)
    X0, X1 = max(0, x1 - pad), min(W, x2 + pad)
    Y0, Y1 = max(0, y1), min(H, y2)
    c = img[Y0:Y1, X0:X1]
    if c.shape[0] < 20 or c.shape[1] < 8:
        return out
    fg = cv2.inRange(cv2.cvtColor(c, cv2.COLOR_BGR2HSV), (30, 35, 25), (95, 255, 255)) == 0
    ch, cw = fg.shape
    cx = (x1 + x2) / 2 - X0

    def band(a, b):
        return fg[int(a * ch):max(int(a * ch) + 1, int(b * ch))]

    def width(a, b, reach):
        m = band(a, b)[:, max(0, int(cx - reach * h)):min(cw, int(cx + reach * h))]
        return float(np.median(m.sum(1)) / h) if m.size else np.nan

    out[0:5] = [width(.02, .16, .2), width(.18, .42, .4), width(.45, .62, .4),
                width(.66, .90, .3), width(.90, 1.0, .35)]
    lo, hi = max(0, int(cx - .12 * h)), max(0, int(cx + .12 * h))
    leg = band(.66, .90)[:, lo:hi]
    out[5] = float(leg.mean()) if leg.size else np.nan
    L = cv2.cvtColor(c, cv2.COLOR_BGR2Lab).astype(float)
    hm = np.zeros_like(fg)
    hm[int(.02 * ch):int(.14 * ch), max(0, int(cx - .07 * h)):max(0, int(cx + .07 * h))] = True
    gm = np.zeros_like(fg)
    for s in (-1, 1):
        a0, a1 = sorted((int(cx + s * .14 * h), int(cx + s * .30 * h)))
        gm[int(.40 * ch):int(.62 * ch), max(0, a0):max(0, a1)] = True
    for mask, at in ((hm & fg, 6), (gm & fg, 9)):
        if mask.sum() >= 6:
            v = np.median(L[mask], 0)
            out[at:at + 3] = [v[0], v[1] - 128, v[2] - 128]
    return out


def extract(frames, video, kit_features, step=6):
    """Sample every drawn box every `step` observations, with extra samples early in each track."""
    cap = cv2.VideoCapture(video)
    rows, count = [], {}
    for fr in frames:
        want = []
        for t in fr['tracks']:
            if t.get('staff') or t.get('conf', 1) < 0.30:
                continue
            n = count.get(t['track_id'], 0)
            count[t['track_id']] = n + 1
            if n % step == 0 or (n < 12 and n % 3 == 0):
                want.append(t)
        if not want:
            if not cap.grab():
                break
            continue
        ok, img = cap.read()
        if not ok:
            break
        for t in want:
            rows.append([fr['win_frame'], t['track_id']] + list(map(float, kit_features(img, t['bbox'])))
                        + silhouette(img, t['bbox']) + [np.nan])
    cap.release()
    return np.array(rows, np.float32).reshape(-1, ROW_LEN)
