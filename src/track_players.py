#!/usr/bin/env python3
"""Full-frame player detection + BoT-SORT tracking at the video's full frame rate.

python src/track_players.py --video clip.mp4 --model player_detector.pt --out tracks.json \
    [--imgsz 1280] [--conf 0.10] [--tracker configs/botsort_nogmc.yaml] [--save_video overlay.mp4]

Detection: the player detector runs once on the whole frame at imgsz 1280 (no tiling, so no tile-seam
half boxes). Boxes go through NMS (IoU 0.5) and partial-box removal (lower-body boxes inside a taller,
stronger box are dropped), then Ultralytics BoT-SORT (no ReID, no camera motion compensation by default).
The tracker output gets the same partial-box removal again.

Without --model the detector falls back to the COCO 'person' class of the stock model named by
--fallback_model. A player detector fine-tuned on broadcast field hockey gives better results.

Output: {"name", "runtime_s", "detect_runtime_s", "track_runtime_s", "n_frames", "fps",
  "frames": [{"win_frame": i, "tracks": [{"track_id", "conf", "bbox": [x1, y1, x2, y2]}]}]}
"""
import argparse, json, os, time
import cv2, numpy as np, torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils import checks
from common import nms, remove_partial_boxes, intersection, area
import safe_output

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--video', default=None, help='input video (optional if --dets_in is provided without --save_video)')
ap.add_argument('--model', default=None, help='player detector weights (.pt); class 0 is treated as player')
ap.add_argument('--fallback_model', default='yolo11s.pt', help='COCO model used when --model is not given')
ap.add_argument('--imgsz', type=int, default=1280)
ap.add_argument('--conf', type=float, default=0.10, help='detector floor (the tracker also uses low-score boxes)')
ap.add_argument('--tracker', default=os.path.join(HERE, '..', 'configs', 'botsort_nogmc.yaml'))
ap.add_argument('--device', default='cpu')
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--max_frames', type=int, default=0, help='stop after this many frames (0 = whole video)')
ap.add_argument('--out', required=True)
ap.add_argument('--dets_out', default=None, help='also write per-frame detections here')
ap.add_argument('--dets_in', default=None, help='replay cached per-frame detections JSON through the tracker offline')
ap.add_argument('--save_video', default=None, help='also write a simple track overlay video (needs ffmpeg)')
safe_output.add_cli_args(ap)
a = ap.parse_args()
safe_output.configure_cli(a, [getattr(a, 'out', None), getattr(a, 'dets_out', None), getattr(a, 'save_video', None)])

torch.set_num_threads(a.threads)
cached_dets = None
if a.dets_in:
    cached_dets = json.load(open(a.dets_in))['dets']
    model = None
    classes = None
else:
    if not a.video:
        raise SystemExit('--video is required when --dets_in is not set')
    if a.model:
        model = YOLO(a.model)
        classes = [0]
    else:
        model = YOLO(a.fallback_model)
        classes = [k for k, v in model.names.items() if v == 'person']
cfg = IterableSimpleNamespace(**YAML.load(checks.check_yaml(a.tracker)))
tracker = BOTSORT(args=cfg)

cap = None
if a.video:
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f'cannot open video: {a.video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
else:
    fps, W, H = 30.0, 1920, 1080

writer = None
if a.save_video:
    import subprocess
    safe_output.cli_check(a.save_video)
    writer = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                               '-s', f'{W}x{H}', '-r', f'{fps}', '-i', '-', '-c:v', 'libx264', '-preset', 'fast',
                               '-pix_fmt', 'yuv420p', '-crf', '22', a.save_video], stdin=subprocess.PIPE)

frames_out, dets_out = [], []
i = 0
t_det = t_trk = 0.0
dummy_frame = np.zeros((H, W, 3), dtype=np.uint8) if cap is None else None
while True:
    if cached_dets is not None:
        if i >= len(cached_dets):
            break
        if cap is not None:
            ok, f = cap.read()
            if not ok:
                break
        else:
            f = dummy_frame
        B = [b for b in cached_dets[i] if b[4] >= a.conf]
    else:
        ok, f = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        r = model.predict(f, imgsz=a.imgsz, conf=a.conf, iou=0.5, classes=classes, device=a.device, verbose=False)[0]
        B = [[float(v) for v in b] + [float(c)] for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        B = remove_partial_boxes(nms(B, 0.5))
        t_det += time.perf_counter() - t0

    t0 = time.perf_counter()
    arr = np.array([[b[0], b[1], b[2], b[3], b[4], 0.0] for b in B], dtype=np.float32).reshape(-1, 6)
    bx = Boxes(torch.from_numpy(arr), orig_shape=f.shape[:2]).numpy()
    out = tracker.update(bx, f)
    rows = [dict(track_id=int(t[4]), conf=round(float(t[5]), 3), bbox=[round(float(v), 1) for v in t[:4]]) for t in out]
    t_trk += time.perf_counter() - t0

    frames_out.append(rows)
    if a.dets_out:
        dets_out.append([[round(v, 3) for v in b] for b in B])
    if writer is not None:
        img = f.copy()
        for t in rows:
            if t['conf'] < 0.30:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in t['bbox']]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 230, 255), 2, cv2.LINE_AA)
            cv2.putText(img, str(t['track_id']), (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 230, 255), 1, cv2.LINE_AA)
        writer.stdin.write(img.tobytes())
    if i % 100 == 0:
        print(f'  frame {i} dets {len(B)} tracks {len(rows)} det {t_det:.0f}s', flush=True)
    i += 1
    if a.max_frames and i >= a.max_frames:
        break
if cap is not None:
    cap.release()
if writer is not None:
    writer.stdin.close(); writer.wait()

# partial-box removal on the tracker output
t0 = time.perf_counter()
def partial(b, s):
    if area(b) <= 0 or area(s) <= 0:
        return False
    return intersection(s, b) / min(area(s), area(b)) > 0.7 and area(b) < area(s) and (b[3] - b[1]) < 0.7 * (s[3] - s[1])
dedup = []
for rows in frames_out:
    keep = []
    for d in sorted(rows, key=lambda d: -d['conf']):
        if any(partial(d['bbox'], k['bbox']) for k in keep):
            continue
        keep.append(d)
    dedup.append(keep)
t_trk += time.perf_counter() - t0

json.dump(dict(name=os.path.basename(a.out), runtime_s=round(t_det + t_trk, 2), detect_runtime_s=round(t_det, 2),
               track_runtime_s=round(t_trk, 2), n_frames=len(dedup), fps=fps,
               frames=[dict(win_frame=k, tracks=dedup[k]) for k in range(len(dedup))]), safe_output.cli_open(a.out, 'w'))
if a.dets_out:
    json.dump(dict(runtime_s=round(t_det, 2), n_frames=len(dets_out), dets=dets_out), safe_output.cli_open(a.dets_out, 'w'))
print(f'{a.out}: {len(dedup)} frames, detect {t_det:.1f}s ({len(dedup) / max(t_det, 1e-9):.2f} fps), '
      f'track {t_trk:.2f}s, output boxes {sum(len(x) for x in dedup)}')
