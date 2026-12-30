import cv2
import numpy as np
from common10 import *

manifest = load(S["manifest"])
g = "dn"
crops = [
 ("01_dn_1530_ava", 1530, [48, 803]),
 ("02_dn_1560_ava", 1560, [48, 803]),
 ("03_dn_1562_ava", 1562, [48, 803]),
 ("04_dn_1590_ava", 1590, [48]),
]
made = []
data = {tag: load(paths(g, run)["tracks"])["frames"] for tag, run in versions(g).items()}
with heavy("issue10-crops"):
 _, wg = setup(g)
 cr = new(wg, g, "issue10_crops")
 wg.set_run_dir(str(cr))
 for cid, fi, ids in crops:
  panels, info, box = [], {}, None
  for tag in versions(g):
   key = "before" if tag == "9092677" else "after"
   clip = next(x for x in manifest[g]["clips"] if x["tag"] == key and x["start"] <= fi <= x["end"])
   frame = next(f for f in data[tag] if f["win_frame"] == fi)
   ts = {t["track_id"]: t for t in frame["tracks"]}
   if box is None:
    bs = [ts[t]["bbox"] for t in ids if t in ts]
    box = [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]
   w, h = 520, 420
   cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2 - 20
   x0 = int(max(0, min(1920 - w, cx - w / 2)))
   y0 = int(max(0, min(1080 - h, cy - h / 2)))
   cap = cv2.VideoCapture(clip["path"])
   cap.set(cv2.CAP_PROP_POS_FRAMES, fi - clip["start"])
   ok, im = cap.read()
   cap.release()
   assert ok, clip
   im = cv2.resize(im[y0:y0+h, x0:x0+w], (780, 630), interpolation=cv2.INTER_CUBIC)
   bar = np.full((64, 780, 3), 255, np.uint8)
   cv2.putText(bar, f"{key.title()} {tag} | DN frame {fi}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 1, cv2.LINE_AA)
   labels = [l for l in load(clip["labels"])["frames"][str(fi)] if l[0] in ids or "Ava" in str(l[-1])]
   shown = ", ".join(str(l[-1]) for l in labels) or "no Ava box"
   cv2.putText(bar, shown[:70], (10, 51), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1, cv2.LINE_AA)
   panels.append(np.vstack([bar, im]))
   info[tag] = labels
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
print("DONE")
