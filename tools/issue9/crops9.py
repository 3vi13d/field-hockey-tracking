
import subprocess
import cv2
import numpy as np
from common9 import *

renderer = M / "_pipeline/src/render_overlay.py"
assert md5(renderer) == "67e407606fe334b0c8106da418145b34"
manifest = load(S["manifest"])
g = "dn"
root = ROOTS[g]
sys.path.insert(0, str(WT / "src"))
import drawn_names_to_tracks as dn

crops = [
 dict(id="01_dn_1566_t702_single_digit", frame=1566, tid=702, single=True),
 dict(id="02_dn_13100_t480", frame=13100, tid=480),
 dict(id="03_dn_9700_t330_opposition", frame=9700, tid=330),
 dict(id="04_dn_7500_t258_preserved", frame=7500, tid=258),
]
made = []
with heavy("issue9-crops"):
 _, wg = setup(g)
 cr = new(wg, g, "issue9_crops")
 wg.set_run_dir(str(cr))
 video = AI / "Tam vs DelNorte Q2.mp4"
 for c in crops:
  fi, tid = c["frame"], c["tid"]
  panels = []
  info = {}
  box = None
  for tag, run in versions(g).items():
   p = paths(g, run)
   T = load(p["tracks"])
   frame = next(f for f in T["frames"] if f["win_frame"] == fi)
   t = next(t for t in frame["tracks"] if t["track_id"] == tid)
   if c.get("single"):
    D = drawn_map(Path(run) / "dup3sd_b_dn.pkl")
    # Visualize the intermediate stage only, using the canonical renderer's input format.
    for other in frame["tracks"]:
     other["roster_confirmed"] = False
     other.pop("confirmed_jersey", None)
     other.pop("roster_profile", None)
    subset = {k:v for k,v in T.items() if k != "frames"}
    subset["frames"] = [f for f in T["frames"] if fi-5 <= f["win_frame"] <= fi+5]
    for f in subset["frames"]:
     if f["win_frame"] == fi: continue
     for other in f["tracks"]:
      other["roster_confirmed"] = False
      other.pop("confirmed_jersey", None)
      other.pop("roster_profile", None)
    dn.apply(subset, {"drawn": {k:v for k,v in D.items() if fi-5 <= k[0] <= fi+5}}, dn.roster_names(str(root)))
    tp = cr / f"{c['id']}_{tag}_tracks.json"
    save(tp, subset, g)
    video_out = cr / f"{c['id']}_{tag}.mp4"
    cmd = [PY, "-B", str(renderer), "--video", str(video), "--tracks", str(tp), "--ball", p["ball"],
           "--homography", "_pipeline/pitch_H.npz", "--player-profiles", "_pipeline/player_profiles.json",
           "--out", str(video_out), "--out-size", "1920x1080", "--preset", "fast", "--crf", "16",
           "--start", str(fi), "--end", str(fi), "--title", "issue9 single-digit " + tag, "--run-dir", str(cr)]
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=env_for(cr))
    if r.returncode: raise RuntimeError(r.stdout[-2000:] + "\n" + r.stderr[-3000:])
    clip = dict(start=fi, path=str(video_out), labels=str(video_out)+".labels.json")
    stage = "single-digit stage"
   else:
    key = "before" if tag == "aa3597c" else "after"
    clip = next((x for x in manifest[g]["clips"] if x["tag"] == key and x["start"] <= fi <= x["end"]), None)
    if clip is None:
     video_out = cr / f"{c['id']}_{tag}.mp4"
     cmd = [PY, "-B", str(renderer), "--video", str(video), "--tracks", p["tracks"], "--ball", p["ball"],
            "--homography", "_pipeline/pitch_H.npz", "--player-profiles", "_pipeline/player_profiles.json",
            "--out", str(video_out), "--out-size", "1920x1080", "--preset", "fast", "--crf", "16",
            "--start", str(fi), "--end", str(fi), "--title", "issue9 " + tag, "--run-dir", str(cr)]
     r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=env_for(cr))
     if r.returncode: raise RuntimeError(r.stdout[-2000:] + "\n" + r.stderr[-3000:])
     clip = dict(start=fi, path=str(video_out), labels=str(video_out)+".labels.json")
    D = drawn_map(p["drawn"])
    stage = "final output"
   b = t["bbox"]
   if box is None: box = b
   w, h = 400, 360
   cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2-30
   x0 = int(max(0,min(1920-w,cx-w/2)))
   y0 = int(max(0,min(1080-h,cy-h/2)))
   cap=cv2.VideoCapture(clip["path"])
   cap.set(cv2.CAP_PROP_POS_FRAMES,fi-clip["start"])
   ok,im=cap.read(); cap.release()
   assert ok, clip
   im=cv2.resize(im[y0:y0+h,x0:x0+w],(800,720),interpolation=cv2.INTER_CUBIC)
   bar=np.full((64,800,3),255,np.uint8)
   shown = tag if tag=="aa3597c" else subprocess.check_output(["git","-C",str(WT),"rev-parse","--short=7","HEAD"],text=True).strip()
   title=f'{"Before" if tag=="aa3597c" else "After"} {shown} | DN frame {fi} | track {tid}'
   cv2.putText(bar,title,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),1,cv2.LINE_AA)
   cv2.putText(bar,stage,(10,51),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1,cv2.LINE_AA)
   panels.append(np.vstack([bar,im]))
   info[tag]=dict(drawn=D.get((fi,tid)),labels=[l for l in load(clip["labels"])["frames"][str(fi)] if l[0]==tid])
   del T
  combined=np.hstack([panels[0],np.full((panels[0].shape[0],4,3),255,np.uint8),panels[1]])
  ok,enc=cv2.imencode(".jpg",combined,[cv2.IMWRITE_JPEG_QUALITY,92]);assert ok
  _,wg=setup(g);wg.set_run_dir(str(cr))
  out=cr/f'{c["id"]}_before_after.jpg'
  with wg.guarded_open(str(out),"wb") as f:f.write(enc.tobytes())
  made.append(str(out))
  print(out,info,flush=True)
S["crops"]=made
persist()
