"""Band extraction with clean kit sampling in one video pass.

Same rows and values as the v6.16 band extraction followed by clean_kit_bands.py:
- rows: every visible A or B player box with conf >= 0.30 that is not staff;
- interpolated boxes contribute no kit sample (NaN);
- a detected box overlapped by another player's box is sampled only from pixels outside the
  other boxes; a band with no clean pixels is unknown (NaN);
- other boxes keep the standard extract_box_3band_features values.
Also saves overlap_removed and overlap, as clean_kit_bands.py does.

Usage: extract_clean_bands.py ROOT VIDEO TRACKS_JSON OUT_NPZ [--run-dir DIR]
"""
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import safe_output as wg
from adaptive_kit_v3 import extract_box_3band_features
from clean_kit_bands import _box, _overlaps, clean_box_bands, overlap_flags, removed_by_cleaning

COLS = ['fi', 'tid', 'teamB', 'interp', 'up_L', 'up_a', 'up_b', 'mid_L', 'mid_a', 'mid_b',
        'sock_L', 'sock_a', 'sock_b']


def main():
    root, video, tracks_path, out_path = sys.argv[1:5]
    if "--run-dir" in sys.argv:
        wg.set_run_dir(sys.argv[sys.argv.index("--run-dir") + 1])
    else:
        wg.begin_run(os.path.abspath(root), "kit_clean_sampling")
    t0 = time.perf_counter()
    frames = json.load(open(tracks_path))["frames"]
    cap = cv2.VideoCapture(video)
    rows, removed, overlap = [], [], []
    fi = 0
    while fi < len(frames):
        ok, img = cap.read()
        if not ok:
            break
        fr = frames[fi]
        if fr["win_frame"] != fi:
            raise ValueError("tracks are not indexed by frame")
        tracks = fr["tracks"]
        for t, hit in zip(tracks, overlap_flags([t["bbox"] for t in tracks])):
            if hit:
                overlap.append((fi, int(t["track_id"])))
        height, width = img.shape[:2]
        players = [(int(t["track_id"]), _box(t["bbox"], width, height), t["bbox"]) for t in tracks]
        own_box = {}
        for tid, box, raw in players:
            own_box.setdefault(tid, (box, raw))
        for t in tracks:
            if t.get("team") not in ("A", "B") or t.get("staff") or t.get("conf", 1) < 0.30:
                continue
            tid = int(t["track_id"])
            head = [fi, tid, 0 if t["team"] == "A" else 1, 1 if t.get("interpolated") else 0]
            flag = False
            if t.get("interpolated"):
                bands = [np.nan] * 9
            else:
                box, raw = own_box[tid]
                others = [b for otid, b, _ in players if otid != tid and _overlaps(box, b)]
                if others:
                    bands = clean_box_bands(img, raw, others)
                    after = np.asarray(bands, float)
                    if np.isnan(after[0:3]).any() or np.isnan(after[6:9]).any():
                        before = np.asarray(extract_box_3band_features(img, t["bbox"])[:9], float)
                        flag = removed_by_cleaning(before, after)
                else:
                    bands = extract_box_3band_features(img, t["bbox"])[:9]
            rows.append(head + [float(x) for x in bands])
            removed.append(flag)
        fi += 1
    cap.release()
    wg.save_npz(wg.out_path(out_path), rows=np.array(rows, float), cols=np.array(COLS),
                overlap_removed=np.array(removed, bool),
                overlap=np.asarray(overlap, np.int32).reshape(-1, 2))
    print(json.dumps(dict(frames_read=fi, rows=len(rows), overlap_removed=int(sum(removed)),
                          seconds=round(time.perf_counter() - t0, 2))))


if __name__ == "__main__":
    main()
