#!/usr/bin/env python3
"""Parallel per-frame RapidOCR on Team A player torso crops + single-digit geometry.
Outputs ocr_A_reads_every_frame.json and raw_digit_geom.json (frame/tid-keyed).
"""
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor
import cv2

_OCR = None
def _init_worker():
    global _OCR
    from rapidocr_onnxruntime import RapidOCR
    _OCR = RapidOCR(use_angle_cls=False, intra_op_num_threads=1, inter_op_num_threads=1)

def _proc_chunk(args):
    video, frame_tasks, min_h = args
    cap = cv2.VideoCapture(video)
    reads_out = {}
    geom_out = {}
    if not frame_tasks:
        return reads_out, geom_out
    start_f = frame_tasks[0][0]
    end_f = frame_tasks[-1][0]
    by_f = {fi: boxes for fi, boxes in frame_tasks}
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    fi = start_f
    while fi <= end_f:
        ok, img = cap.read()
        if not ok:
            break
        boxes = by_f.get(fi)
        if boxes:
            H, W = img.shape[:2]
            for tid, bb in boxes:
                x1, y1, x2, y2 = bb
                h, w = y2 - y1, x2 - x1
                if h < min_h or w < 8:
                    continue
                a = max(0, int(y1)); b = min(H, int(y1 + 0.62 * h))
                c = max(0, int(x1 - 0.15 * w)); d = min(W, int(x2 + 0.15 * w))
                crop = img[a:b, c:d]
                if crop.size == 0:
                    continue
                big = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                res, _ = _OCR(big, use_det=True, use_cls=False, use_rec=True)
                if not res:
                    continue
                key = f"{fi}:{tid}"
                rlist = []
                glist = []
                player_left = (x1 - c) * 3.0
                pw = (x2 - x1) * 3.0
                for pts, txt, conf in res:
                    s = "".join(ch for ch in str(txt).strip() if ch.isdigit())
                    if not s or len(s) > 2:
                        continue
                    cf = round(float(conf), 4)
                    rlist.append([s, cf])
                    if len(s) == 1:
                        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                        bw = max(xs) - min(xs); bh = max(ys) - min(ys)
                        if bh > 1 and pw > 1:
                            cx = (min(xs) + max(xs)) / 2.0
                            glist.append(dict(digit=s, cf=cf, aspect=round(float(bw/bh), 3), width_ratio=round(float(bw/pw), 3), rel_cx=round(float((cx-player_left)/pw), 3), box_w=round(float(w), 1), box_h=round(float(h), 1)))
                if rlist:
                    reads_out[key] = {"reads": rlist}
                if glist:
                    geom_out[key] = glist
        fi += 1
    cap.release()
    return reads_out, geom_out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out-reads", required=True)
    ap.add_argument("--out-geom", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--min-h", type=float, default=45.0)
    ap.add_argument("--team", default="A")
    args = ap.parse_args()
    t0 = time.perf_counter()
    T = json.load(open(args.tracks))
    tasks = []
    total_boxes = 0
    for fr in T["frames"]:
        fi = fr["win_frame"]
        bs = [(int(t["track_id"]), t["bbox"]) for t in fr["tracks"] if t.get("team") == args.team and not t.get("staff") and not t.get("interpolated") and t.get("conf", 1) >= 0.30]
        if bs:
            tasks.append((fi, bs))
            total_boxes += len(bs)
    n = len(tasks)
    nw = max(1, min(args.workers, n))
    nc = min(n, nw * 6)
    chunks = [tasks[i*n//nc:(i+1)*n//nc] for i in range(nc)]
    print(f"OCR starting: {n} frames, {total_boxes} boxes, {nw} workers, {nc} chunks", flush=True)
    reads_all, geom_all = {}, {}
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(max_workers=nw, initializer=_init_worker) as ex:
        futs = [ex.submit(_proc_chunk, (args.video, ch, args.min_h)) for ch in chunks]
        done = 0
        for f in as_completed(futs):
            r, g = f.result()
            reads_all.update(r); geom_all.update(g); done += 1
            if done % 8 == 0 or done == nc:
                print(f"  chunks {done}/{nc} ({time.perf_counter()-t0:.1f}s) reads={len(reads_all)}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_reads)), exist_ok=True)
    json.dump(reads_all, open(args.out_reads, "w"))
    json.dump(geom_all, open(args.out_geom, "w"))
    dt = time.perf_counter() - t0
    print(f"OCR DONE: {len(reads_all)} read keys, {len(geom_all)} geom keys in {dt:.2f}s", flush=True)

if __name__ == "__main__":
    main()
