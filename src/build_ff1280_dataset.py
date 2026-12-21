#!/usr/bin/env python3
"""Build a full-frame training set (classes 0 player, 1 ball) for fine-tuning the player detector at 1280 px.

Sources:
  home: hand-labelled full frames of the home-ground labelling clip (done frames with the ball set). The held-out
        blocks HO1 (k 0-30) and HO2 (k 330-369) plus a 10-frame buffer are never used, so ball recall can be checked there.
  clips: the three benchmark clips. Each clip is split in time on label index k (label frame k = window frame 60 + 6k):
        train k 0-84, buffer 85-99 (unused), held out k 100-149 (unused in training and validation).
        On training label frames: hand-labelled player boxes, plus clean auto-labels = overlapping-tile detections whose
        foot point is inside the pitch region (margin 0.6) and that are not duplicates of a hand box. A detection is a
        duplicate of a hand box if IoU >= 0.45, or if one mostly contains the other (intersection / min area > 0.6) and is
        less than 0.8 times as tall (partial box); a neighbouring player whose box merely overlaps a hand box is kept.
        Auto-label confidence: conf >= 0.25, or conf >= 0.10 if a detection in at least one neighbouring sampled frame
        (+-6 window frames) overlaps it with IoU >= 0.4. Duplicate auto-labels of the same player are merged.
        Detections outside the pitch region are not labelled, so off-field objects are learned as background.
  validation (early stopping only): home k 300-319 and clip k 85-89.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
import cv2
import numpy as np


def import_pitch_region(pitch_mask_path: str):
    """Load pitch_region from pitch_mask.py, which is a command-line script, without running its argument parsing."""
    import ast
    tree = ast.parse(Path(pitch_mask_path).read_text())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pitch_region"]
    if not fn:
        raise AttributeError(f"'pitch_region' function not found in {pitch_mask_path}")
    ns = {"cv2": cv2, "np": np}
    exec(compile(ast.Module(body=fn, type_ignores=[]), str(pitch_mask_path), "exec"), ns)
    return ns["pitch_region"]


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(a):
    return max(0, a[2] - a[0]) * max(0, a[3] - a[1])


def iou(a, b):
    it = inter(a, b)
    u = area(a) + area(b) - it
    return it / u if u > 0 else 0


def iom(a, b):
    m = min(area(a), area(b))
    return inter(a, b) / m if m > 0 else 0


def write_sample(out_dir, split, name, img_or_path, boxes):
    dst = os.path.join(out_dir, "images", split, f"{name}.jpg")
    if isinstance(img_or_path, str):
        shutil.copy(img_or_path, dst)
    else:
        cv2.imwrite(dst, img_or_path, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lines = []
    for c, x1, y1, x2, y2 in boxes:
        x1, x2 = max(0, x1), min(1920, x2)
        y1, y2 = max(0, y1), min(1080, y2)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(f"{c} {(x1+x2)/2/1920:.6f} {(y1+y2)/2/1080:.6f} {(x2-x1)/1920:.6f} {(y2-y1)/1080:.6f}")
    lbl_dst = os.path.join(out_dir, "labels", split, f"{name}.txt")
    with open(lbl_dst, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def main():
    default_pitch_mask = Path(__file__).resolve().parent / "pitch_mask.py"

    parser = argparse.ArgumentParser(description="Build full-frame 1280 dataset for player detector training.")
    parser.add_argument("--out", default="ds_ff1280", help="Output directory path.")
    parser.add_argument("--pitch_mask", default=str(default_pitch_mask), help="Path to pitch_mask.py.")
    parser.add_argument("--auto_conf", type=float, default=0.25, help="High confidence threshold for auto-labels.")
    parser.add_argument("--auto_conf_low", type=float, default=0.10, help="Low confidence threshold for temporal confirmation.")
    parser.add_argument("--margin", type=float, default=0.6, help="Pitch margin multiplier.")

    # Home-ground dataset args (optional)
    parser.add_argument("--home_prefill", default=None, help="Path to home prefill JSON.")
    parser.add_argument("--home_labels", default=None, help="Path to home labels JSON.")
    parser.add_argument("--home_frames_dir", default="", help="Base directory path for home image files.")

    # Benchmark clips 1..3
    for n in (1, 2, 3):
        parser.add_argument(f"--clip{n}_video", default=None, help=f"Path to clip{n} video.")
        parser.add_argument(f"--clip{n}_labels", default=None, help=f"Path to clip{n} labels JSON.")
        parser.add_argument(f"--clip{n}_dets", default=None, help=f"Path to clip{n} overlapping-tile detections JSON.")

    args = parser.parse_args()

    pitch_region = import_pitch_region(args.pitch_mask)

    out = os.path.abspath(args.out)
    if os.path.exists(out):
        shutil.rmtree(out)
    for s in ("train", "val"):
        os.makedirs(os.path.join(out, "images", s), exist_ok=True)
        os.makedirs(os.path.join(out, "labels", s), exist_ok=True)

    stats = {}

    # Process home-ground frames if provided
    if args.home_prefill and args.home_labels:
        with open(args.home_prefill, "r") as f:
            p_data = json.load(f)
        cf2k = {str(item["clip_frame"]): item["k"] for item in p_data["frames"]}
        k2file = {item["k"]: item["file"] for item in p_data["frames"]}

        with open(args.home_labels, "r") as f:
            l_frames = json.load(f)["frames"]

        hs = {"train": 0, "val": 0, "players": 0, "balls": 0}
        for cf, e in l_frames.items():
            if cf not in cf2k:
                continue
            k = cf2k[cf]
            if not e.get("done") or (e.get("ball") or {}).get("visible") is None:
                continue
            if k <= 40 or 320 <= k <= 379:
                continue
            split = "val" if 300 <= k <= 319 else "train"
            boxes = [(0, *b) for b in ([x["x1"], x["y1"], x["x2"], x["y2"]] for x in e["boxes"])]
            bl = e["ball"]
            if bl.get("visible") is True:
                boxes.append((1, bl["x"] - 6, bl["y"] - 6, bl["x"] + 6, bl["y"] + 6))
                hs["balls"] += 1
            hs["players"] += len(e["boxes"])
            hs[split] += 1
            src_img_path = os.path.join(args.home_frames_dir, k2file[k])
            write_sample(out, split, f"home_k{k:04d}", src_img_path, boxes)
        stats["home"] = hs

    # Benchmark clips 1..3
    clips = {
        "clip1": (getattr(args, "clip1_video"), getattr(args, "clip1_labels"), getattr(args, "clip1_dets")),
        "clip2": (getattr(args, "clip2_video"), getattr(args, "clip2_labels"), getattr(args, "clip2_dets")),
        "clip3": (getattr(args, "clip3_video"), getattr(args, "clip3_labels"), getattr(args, "clip3_dets")),
    }

    for cn, (video_path, labels_path, dets_path) in clips.items():
        if not (video_path and labels_path and dets_path):
            continue

        with open(labels_path, "r") as f:
            g_data = json.load(f)["frames"]
        g_by_k = {v["k"]: [e["bbox"] for e in v["players"].values() if e.get("status") == "box"] for v in g_data.values()}

        with open(dets_path, "r") as f:
            ov = json.load(f)["dets"]

        cap = cv2.VideoCapture(video_path)
        fr = {}
        for i in range(0, 60 + 6 * 89 + 1):
            ok, f = cap.read()
            if not ok:
                break
            if i >= 60 and (i - 60) % 6 == 0:
                fr[i] = f
        cap.release()

        cs = {
            "train": 0,
            "val": 0,
            "hand_boxes": 0,
            "auto_boxes": 0,
            "offfield_dets_as_background": 0,
            "auto_rejected_unconfirmed": 0,
            "auto_rejected_lowconf": 0,
            "auto_lowconf_confirmed": 0,
            "frames_total_boxes": [],
        }

        for k in list(range(0, 90)):
            i = 60 + 6 * k
            split = "val" if k >= 85 else "train"
            f = fr[i]
            hs_ = [b[3] - b[1] for b in ov[i]] or [100]
            m = pitch_region(f, int(round(args.margin * float(np.median(hs_)))))
            h_m, w_m = m.shape

            def on_pitch(b):
                x = int(round((b[0] + b[2]) / 2))
                y = int(round(b[3]))
                return 0 <= x < w_m and 0 <= y < h_m and m[y, x] > 0

            hand = g_by_k.get(k, [])
            boxes = [(0, *b) for b in hand]
            cs["hand_boxes"] += len(hand)
            autos = []

            def dup_hand(b):
                for g in hand:
                    if iou(b, g) >= 0.45:
                        return True
                    if iom(b, g) > 0.6 and ((b[3] - b[1]) < 0.8 * (g[3] - g[1]) or (g[3] - g[1]) < 0.8 * (b[3] - b[1])):
                        return True
                return False

            for b in sorted(ov[i], key=lambda b: -b[4]):
                if not on_pitch(b):
                    cs["offfield_dets_as_background"] += 1
                    continue
                if dup_hand(b):
                    continue
                if b[4] < args.auto_conf_low:
                    cs["auto_rejected_lowconf"] += 1
                    continue
                if b[4] < args.auto_conf:
                    nb = [j for j in (i - 6, i + 6) if 0 <= j < len(ov)]
                    if not any(any(iou(b, c) >= 0.4 for c in ov[j]) for j in nb):
                        cs["auto_rejected_unconfirmed"] += 1
                        continue
                    cs["auto_lowconf_confirmed"] += 1
                if any(iou(b, c) > 0.5 or (iom(b, c) > 0.6 and (b[3] - b[1]) < 0.8 * (c[3] - c[1])) for c in autos):
                    continue
                autos.append(b)

            boxes += [(0, *b[:4]) for b in autos]
            cs["auto_boxes"] += len(autos)
            cs[split] += 1
            cs["frames_total_boxes"].append(len(boxes))
            write_sample(out, split, f"{cn}_k{k:04d}", f, boxes)

        n = cs["train"] + cs["val"]
        if n > 0:
            cs["mean_hand_boxes"] = round(cs["hand_boxes"] / n, 2)
            cs["mean_auto_boxes"] = round(cs["auto_boxes"] / n, 2)
            cs["mean_total_boxes"] = round((cs["hand_boxes"] + cs["auto_boxes"]) / n, 2)
            cs["min_total_boxes"] = min(cs["frames_total_boxes"])
            cs["max_total_boxes"] = max(cs["frames_total_boxes"])
        del cs["frames_total_boxes"]
        stats[cn] = cs

    data_yaml_content = f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: player\n  1: ball\n"
    with open(os.path.join(out, "data.yaml"), "w") as f:
        f.write(data_yaml_content)

    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)

    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()