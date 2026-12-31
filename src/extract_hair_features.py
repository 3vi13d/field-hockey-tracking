"""Offline hair features for per-player appearance signatures.

For each sampled team A box: the colour of the darker head pixels, how far hair-coloured pixels
continue below the head, and the share of dark head pixels. Nothing here depends on a player.

Usage: extract_hair_features.py ROOT VIDEO TRACKS_JSON OUT_NPZ
"""
import json
import os
import sys

import cv2
import numpy as np

STEP = 3
COLS = ("fi", "tid", "hair_L", "hair_a", "hair_b", "hair_len", "hair_dark", "head_L")


def hair_features(img, bb):
    x1, y1, x2, y2 = [int(round(v)) for v in bb]
    h, w = y2 - y1, x2 - x1
    if h < 30 or w < 8:
        return None
    c = img[max(0, y1):max(0, y1 + int(0.45 * h)), max(0, x1):max(0, x2)]
    if c.shape[0] < 10 or c.shape[1] < 6:
        return None
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    grass = (hue >= 30) & (hue <= 95) & (sat > 35)
    blue = (hue >= 96) & (hue <= 135) & (sat > 60)
    white = (sat < 40) & (val > 170)
    fg = ~(grass | blue | white)
    top = fg[:max(1, int(0.16 * h))]
    if top.sum() < 6:
        return None
    cx = np.median(np.nonzero(top)[1])
    lo, hi = int(max(0, cx - 0.09 * h)), int(min(c.shape[1], cx + 0.09 * h + 1))
    reg = fg[:, lo:hi]
    lab = cv2.cvtColor(c[:, lo:hi], cv2.COLOR_BGR2Lab).astype(np.float32)
    k = max(1, int(0.12 * h))
    head = lab[:k][reg[:k]]
    if len(head) < 5:
        return None
    mid = np.median(head[:, 0])
    med = np.median(head[head[:, 0] <= mid], 0)
    d = np.abs(lab - med)
    sim = reg & (d[..., 0] < 25) & (d[..., 1] < 8) & (d[..., 2] < 10)
    below = sim.sum(1)[k:int(0.40 * h)]
    length = float((below >= max(2, 0.03 * h)).mean()) if len(below) else np.nan
    return [med[0], med[1] - 128, med[2] - 128, length, float((head[:, 0] < 90).mean()), float(mid)]


def main():
    root, video, tracks, out = sys.argv[1:5]
    sys.path.insert(0, os.path.abspath(root))
    import safe_output as wg
    wg.begin_run(os.path.abspath(root), "hair_features")
    with open(tracks) as f:
        frames = json.load(f)["frames"]
    cap = cv2.VideoCapture(video)
    cv2.setNumThreads(1)
    rows = []
    for fr in frames:
        fi = fr["win_frame"]
        if fi % STEP:
            if not cap.grab():
                break
            continue
        ok, img = cap.read()
        if not ok:
            break
        for t in fr["tracks"]:
            if t.get("team") != "A" or t.get("staff") or t.get("interpolated") or t.get("conf", 1) < 0.30:
                continue
            v = hair_features(img, t["bbox"])
            if v is not None:
                rows.append([fi, t["track_id"], *v])
    cap.release()
    path = wg.out_path(out)
    wg.save_npz(path, compressed=True, rows=np.asarray(rows, np.float32).reshape(-1, len(COLS)), cols=np.array(COLS))
    print(path, len(rows))


if __name__ == "__main__":
    main()
