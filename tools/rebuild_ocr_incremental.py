#!/usr/bin/env python3
"""Incremental per-frame RapidOCR on Team A boxes: reuses exact cached reads/geom
for any (frame, rounded_bbox) that was already team=='A' in a previous OCR run,
and runs 16-worker RapidOCR only on newly-recovered Team A boxes."""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rebuild_ocr_reads as base

def bkey(fi, bb):
    return (int(fi), int(round(bb[0])), int(round(bb[1])), int(round(bb[2])), int(round(bb[3])))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prev-tracks", required=True)
    ap.add_argument("--prev-reads", required=True)
    ap.add_argument("--prev-geom", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--min-h", type=float, default=35.0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Index previous Team A boxes -> (fi, prev_tid)
    prev_T = json.load(open(args.prev_tracks))
    prev_reads = json.load(open(args.prev_reads))
    prev_geom = json.load(open(args.prev_geom))
    prev_A = {}
    for f in prev_T["frames"]:
        fi = f["win_frame"]
        for t in f["tracks"]:
            if t.get("team") == "A" and not t.get("staff") and t.get("conf", 1) >= 0.30:
                prev_A[bkey(fi, t["bbox"])] = f"{fi}:{t['track_id']}"

    new_T = json.load(open(args.tracks))
    reads_all = {}
    geom_all = {}
    todo_by_f = []
    reused = 0
    todo_boxes = 0
    for f in new_T["frames"]:
        fi = f["win_frame"]
        missing = []
        for t in f["tracks"]:
            if t.get("team") != "A" or t.get("staff") or t.get("conf", 1) < 0.30:
                continue
            bb = t["bbox"]
            if (bb[3] - bb[1]) < args.min_h or (bb[2] - bb[0]) < 8:
                continue
            bk = bkey(fi, bb)
            nk = f"{fi}:{t['track_id']}"
            pk = prev_A.get(bk)
            if pk is not None:
                reused += 1
                if pk in prev_reads:
                    reads_all[nk] = prev_reads[pk]
                if pk in prev_geom:
                    geom_all[nk] = prev_geom[pk]
            else:
                missing.append((t["track_id"], bb))
                todo_boxes += 1
        if missing:
            todo_by_f.append((fi, missing))

    print(f"Incremental OCR: reused={reused} boxes (cached reads={len(reads_all)}, geom={len(geom_all)}), todo={todo_boxes} boxes across {len(todo_by_f)} frames", flush=True)

    if todo_by_f:
        n_chunks = min(96, max(args.workers * 2, len(todo_by_f) // 250 + 1))
        step = (len(todo_by_f) + n_chunks - 1) // n_chunks
        chunks = [(args.video, todo_by_f[i:i+step], args.min_h) for i in range(0, len(todo_by_f), step)]
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=base._init_worker) as ex:
            for r_part, g_part in ex.map(base._proc_chunk, chunks):
                reads_all.update(r_part)
                geom_all.update(g_part)
                done += 1
                if done % 8 == 0 or done == len(chunks):
                    print(f"  chunks {done}/{len(chunks)} ({time.perf_counter()-t0:.1f}s) total_reads={len(reads_all)}", flush=True)

    json.dump(reads_all, open(out_dir / "ocr_A_reads_every_frame.json", "w"))
    json.dump(geom_all, open(out_dir / "raw_digit_geom.json", "w"))
    print(f"OCR DONE: {len(reads_all)} read keys, {len(geom_all)} geom keys in {time.perf_counter()-t0:.2f}s", flush=True)

if __name__ == "__main__":
    main()
