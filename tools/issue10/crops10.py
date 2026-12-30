import subprocess
import cv2
import numpy as np
from common10 import *

renderer = M / "_pipeline/src/render_overlay.py"
assert md5(renderer) == "67e407606fe334b0c8106da418145b34"
manifest = load(S["manifest"])
g = "mc"
crops = [
 ("01_mc_320_sadie", 320, 13, [13, 1160], "#4 Sadie Baker"),
 ("02_mc_352_sadie", 352, 13, [13, 1160], "#4 Sadie Baker"),
 ("03_mc_26084_separate_players", 26084, 971, [971, 972], "Two separate players"),
 ("04_mc_20805_set_piece", 20805, 797, [2559, 797], "Set piece, two separate players"),
]
made = []
data = {tag: load(paths(g, run)["tracks"])["frames"] for tag, run in versions(g).items()}
with heavy("issue10-crops"):
 _, wg = setup(g)
 cr = new(wg, g, "issue10_crops")
 wg.set_run_dir(str(cr))
 for cid, fi, tid, ids, note in crops:
  panels, info, box = [], {}, None
  for tag in versions(g):
   key = "before" if tag == "9092677" else "after"
   clip = next(x for x in manifest[g]["clips"] if x["tag"] == key and x["start"] <= fi <= x["end"])
   frame = next(f for f in data[tag] if f["win_frame"] == fi)
   ts = {t["track_id"]: t for t in frame["tracks"]}
   if box is None:
    bs = [ts[t]["bbox"] for t in ids if t in ts]
    box = [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]
   w = max(400, int(box[2] - box[0] + 180))
   h = max(360, int(box[3] - box[1] + 180))
   if w * 9 > h * 10:
    h = int(w * .9)
   else:
    w = int(h / .9)
   w, h = min(w, 1920), min(h, 1080)
   cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2 - 30
   x0 = int(max(0, min(1920 - w, cx - w / 2)))
   y0 = int(max(0, min(1080 - h, cy - h / 2)))
   cap = cv2.VideoCapture(clip["path"])
   cap.set(cv2.CAP_PROP_POS_FRAMES, fi - clip["start"])
   ok, im = cap.read()
   cap.release()
   assert ok, clip
   im = cv2.resize(im[y0:y0+h, x0:x0+w], (800, 720), interpolation=cv2.INTER_CUBIC)
   bar = np.full((64, 800, 3), 255, np.uint8)
   title = f'{key.title()} {tag} | MC frame {fi}'
   cv2.putText(bar, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 1, cv2.LINE_AA)
   visible = [t for t in ids if t in ts and ts[t].get("conf", 1) >= .3]
   cv2.putText(bar, f'{note} | visible tracks: {", ".join(map(str, visible))}', (10, 51),
               cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 1, cv2.LINE_AA)
   panels.append(np.vstack([bar, im]))
   info[tag] = dict(visible=visible, labels=[l for l in load(clip["labels"])["frames"][str(fi)] if l[0] in ids])
  combined = np.hstack([panels[0], np.full((panels[0].shape[0], 4, 3), 255, np.uint8), panels[1]])
  ok, enc = cv2.imencode(".jpg", combined, [cv2.IMWRITE_JPEG_QUALITY, 92])
  assert ok
  out = cr / f"{cid}_before_after.jpg"
  with wg.guarded_open(str(out), "wb") as f:
   f.write(enc.tobytes())
  made.append(str(out))
  print(out, info, flush=True)
S["crops"] = made
persist()
