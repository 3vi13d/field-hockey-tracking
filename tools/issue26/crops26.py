from pathlib import Path
from common26 import *
import cv2
import numpy as np

CROPS = [
 dict(id="mc_850_1168", frame=850, tid=1168),
 dict(id="mc_925_1168", frame=925, tid=1168),
 dict(id="mc_7250_315_guard", frame=7250, tid=315),
]
manifest = load(S["manifest"])
T = load(paths("mc", S["runs"]["mc"])["tracks"])
boxes = {(f["win_frame"], t["track_id"]): t["bbox"] for f in T["frames"] for t in f["tracks"]
         if any(f["win_frame"] == c["frame"] and t["track_id"] == c["tid"] for c in CROPS)}
del T

with heavy("issue26-crops"):
 _, wg = setup("mc")
 cr = new(wg, "mc", "issue26_crops")
 wg.set_run_dir(str(cr))
 made = []
 for c in CROPS:
  fi, tid = c["frame"], c["tid"]
  clips = {tag: next(k for k in manifest["mc"]["clips"] if k["tag"] == tag and k["start"] <= fi <= k["end"])
           for tag in ("before", "after")}
  b = boxes[(fi, tid)]
  w, h = 520, 420
  cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2 - 40
  x0 = int(max(0, min(1920 - w, cx - w / 2)))
  y0 = int(max(0, min(1080 - h, cy - h / 2)))
  panels, seen = [], {}
  for tag in ("before", "after"):
   clip = clips[tag]
   cap = cv2.VideoCapture(clip["path"])
   cap.set(cv2.CAP_PROP_POS_FRAMES, fi - clip["start"])
   ok, im = cap.read()
   cap.release()
   assert ok
   im = cv2.resize(im[y0:y0+h, x0:x0+w], (w * 3 // 2, h * 3 // 2), interpolation=cv2.INTER_CUBIC)
   bar = np.full((38, im.shape[1], 3), 255, np.uint8)
   title = f'{"Before dfd57c9" if tag == "before" else "After f8ce8e5"} | MC frame {fi} | track {tid}'
   cv2.putText(bar, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 1, cv2.LINE_AA)
   panels.append(np.vstack([bar, im]))
   seen[tag] = [l for l in load(clip["labels"])["frames"][str(fi)] if l[0] == tid]
  combined = np.hstack([panels[0], np.full((panels[0].shape[0], 4, 3), 255, np.uint8), panels[1]])
  p = cr / f'{c["id"]}_before_after.jpg'
  ok, enc = cv2.imencode(".jpg", combined, [cv2.IMWRITE_JPEG_QUALITY, 88])
  assert ok
  _, wg = setup("mc")
  wg.set_run_dir(str(cr))
  with wg.guarded_open(str(p), "wb") as f:
   f.write(enc.tobytes())
  made.append(str(p))
  print(p, seen, flush=True)
 S["crops"] = made
 persist()
