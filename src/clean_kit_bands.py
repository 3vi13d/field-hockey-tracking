"""Rebuild shirt, mid and sock band samples so kit checks only see clean pixels.

A sample is clean when it comes from a detected box and from pixels that are not
inside another player's box. Interpolated boxes contribute no kit sample.
A band with no clean pixels left is unknown (NaN). Unknown never counts as opposition.
overlap_removed marks detected rows whose shirt or sock band cleaning removed because another
player's box covered it. overlap lists every (frame, track) whose box overlaps another player's box
at the existing IOU_OTHER of the v6.8 signal cache. Name-drop splits digit support where a track
drops out inside a sustained overlap.

Usage: clean_kit_bands.py ROOT VIDEO TRACKS_JSON BANDS_NPZ OUT_NPZ [--run-dir DIR]
Writes only into the current run folder through safe_output.
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import safe_output as wg
from adaptive_kit_v3 import _region_lab_median


IOU_OTHER = 0.10  # same overlap boundary as v6_8/build_signal_cache.py


def overlap_flags(boxes):
    """For each box in a frame, whether another player's box overlaps it at IOU_OTHER."""
    if len(boxes) < 2:
        return np.zeros(len(boxes), dtype=bool)
    b = np.asarray(boxes, float)
    w = np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0])
    h = np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    area = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = np.maximum(1e-6, area[:, None] + area[None, :] - inter)
    iou = inter / union
    np.fill_diagonal(iou, 0.0)
    return (iou >= IOU_OTHER).any(axis=1)


def removed_by_cleaning(before, after):
    """True when cleaning turned a known shirt or sock band into unknown."""
    lost = np.isnan(after) & ~np.isnan(before)
    return bool(lost[0:3].any() or lost[6:9].any())


def _box(bbox, width, height):
    x1, y1, x2, y2 = [int(round(z)) for z in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    return x1, y1, x2, y2


def _overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def clean_box_bands(frame, bbox, other_boxes):
    """Shirt, mid and sock Lab medians from pixels owned by this box only."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = _box(bbox, width, height)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 4:
        return [np.nan] * 9
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 40, 30), (95, 255, 255))
    green = cv2.dilate(green, np.ones((3, 3), np.uint8))
    ok = green == 0
    if other_boxes:
        owned = np.ones(crop.shape[:2], dtype=bool)
        for ox1, oy1, ox2, oy2 in other_boxes:
            ix1, iy1 = max(x1, ox1), max(y1, oy1)
            ix2, iy2 = min(x2, ox2), min(y2, oy2)
            if ix1 < ix2 and iy1 < iy2:
                owned[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1] = False
        ok = ok & owned
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab)
    h, w = crop.shape[:2]
    y_u0, y_u1 = int(0.15 * h), max(int(0.15 * h) + 1, int(0.45 * h))
    y_m0, y_m1 = int(0.48 * h), max(int(0.48 * h) + 1, int(0.68 * h))
    y_s0, y_s1 = int(0.70 * h), max(int(0.70 * h) + 1, int(0.88 * h))
    x_0, x_1 = int(0.25 * w), max(int(0.25 * w) + 1, int(0.75 * w))
    xs_0, xs_1 = int(0.20 * w), max(int(0.20 * w) + 1, int(0.80 * w))
    up, _ = _region_lab_median(lab, ok, y_u0, y_u1, x_0, x_1, min_frac=0.15, min_px=4)
    mid, _ = _region_lab_median(lab, ok, y_m0, y_m1, x_0, x_1, min_frac=0.15, min_px=4)
    sock, _ = _region_lab_median(lab, ok, y_s0, y_s1, xs_0, xs_1, min_frac=0.10, min_px=5)
    return list(up) + list(mid) + list(sock)


def main():
    root, video, tracks_path, bands_path, out_path = sys.argv[1:6]
    if "--run-dir" in sys.argv:
        wg.set_run_dir(sys.argv[sys.argv.index("--run-dir") + 1])
    else:
        wg.begin_run(os.path.abspath(root), "kit_clean_sampling")

    with np.load(bands_path) as z:
        rows = np.array(z["rows"], float)
        cols = z["cols"] if "cols" in z.files else None
    frames = json.load(open(tracks_path))["frames"]

    removed = np.zeros(len(rows), dtype=bool)
    overlap = []
    by_frame = {}
    for i, row in enumerate(rows):
        by_frame.setdefault(int(row[0]), []).append(i)

    cap = cv2.VideoCapture(video)
    stats = dict(rows=len(rows), interpolated=0, overlap_recomputed=0, unchanged=0,
                 shirt_unknown=0, sock_unknown=0)
    fi = 0
    while True:
        ok, img = cap.read()
        if not ok or fi >= len(frames):
            break
        tracks = frames[fi]["tracks"]
        for t, hit in zip(tracks, overlap_flags([t["bbox"] for t in tracks])):
            if hit:
                overlap.append((fi, int(t["track_id"])))
        indexes = by_frame.get(fi)
        if indexes:
            height, width = img.shape[:2]
            players = []
            for t in frames[fi]["tracks"]:
                players.append((int(t["track_id"]), _box(t["bbox"], width, height), t["bbox"]))
            boxes_by_tid = {}
            for tid, box, raw in players:
                boxes_by_tid.setdefault(tid, (box, raw))
            for i in indexes:
                row = rows[i]
                tid = int(row[1])
                if row[3]:
                    row[4:13] = np.nan
                    stats["interpolated"] += 1
                    continue
                own = boxes_by_tid.get(tid)
                if own is None:
                    stats["unchanged"] += 1
                    continue
                box, raw = own
                others = [b for otid, b, _ in players if otid != tid and _overlaps(box, b)]
                if not others:
                    stats["unchanged"] += 1
                    continue
                before = row[4:13].copy()
                row[4:13] = clean_box_bands(img, raw, others)
                removed[i] = removed_by_cleaning(before, row[4:13])
                stats["overlap_recomputed"] += 1
        fi += 1
    cap.release()
    stats["shirt_unknown"] = int(np.isnan(rows[:, 4:7]).any(axis=1).sum())
    stats["sock_unknown"] = int(np.isnan(rows[:, 10:13]).any(axis=1).sum())
    stats["frames_read"] = fi
    stats["overlap_removed"] = int(removed.sum())
    payload = {"rows": rows, "overlap_removed": removed,
               "overlap": np.asarray(overlap, np.int32).reshape(-1, 2)}
    if cols is not None:
        payload["cols"] = cols
    wg.save_npz(wg.out_path(out_path), **payload)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
