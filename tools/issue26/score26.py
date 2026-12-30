import os, json
from pathlib import Path
from collections import Counter
from common26 import *

Q = Path(PROMOTED["gate"])
assert md5(Q / "rendered_film_known_failures.json") == md5(WT / "tools/rendered_film_known_failures.json")
pq = mod(Q / "promotion_qa_gate.py", "pq26")
cfg = load(Q / "promotion_qa_config.json")
fl = cfg["score_floors"]
_, wg = setup("mc")
run = new(wg, "mc", "issue26_final_eval")
S.update(gate=str(Q), eval=str(run))
persist()
scores, invariants, problems = {}, {}, []

with heavy("issue26-score"):
 for g in ("dn", "mc"):
  root = ROOTS[g]
  scores[g] = {}
  for tag, r in versions(g).items():
   p = paths(g, r)
   s = pq.score_inputs(g, {}, str(root), p["drawn"], run, fl)
   d = drawn_map(p["drawn"])
   res = {k: s.get(k) for k in ("precision", "precision_num", "precision_den", "coverage", "coverage_num",
          "coverage_den", "wrong", "corrections_passed", "corrections_failed")}
   cwd = os.getcwd()
   os.chdir(root)
   try:
    src = Q / ("score_names_dn_v2.py" if g == "dn" else "score_names_mc.py")
    live = root / ("v6_14_camera_pan/heldout_scoring/score_names_v2.py" if g == "dn" else "v6_5/score_names.py")
    os.environ["FHT_RUN_DIR"] = str(run)
    env = {"__name__": "sn", "__file__": str(live)}
    exec(compile(src.read_text(), str(live), "exec"), env)
    if g == "dn":
     c = fl["dn_label_correction"]
     env["LAB"] = env["apply_label_corrections"](env["LAB"], [c])
     env["SEGS"] = env["apply_segment_splits"](env["SEGS"], env["LAB"], [c])
    full = env["score"](d)
    res["fourteen_as_four"] = sum(str(x.get("truth")) == "14" and str(x.get("drawn")) == "4" for x in full["rows"])
   finally:
    os.chdir(cwd)
    os.environ.pop("FHT_RUN_DIR", None)
   T = load(p["tracks"])
   shown = Counter()
   gk = []
   for f in T["frames"]:
    for t in f["tracks"]:
     if t.get("team") == "A" and not t.get("staff") and t.get("conf", 1) >= .30 and t.get("roster_confirmed"):
      num = (t.get("roster_profile") or {}).get("jersey_number")
      if num is not None:
       shown[(f["win_frame"], str(num))] += 1
       if str(num) == "9":
        gk.append([f["win_frame"], t["track_id"]])
   counts = Counter()
   for (fi, tid), v in d.items():
    if v is not None and not (isinstance(v, (tuple, list)) and v[0] is None):
     counts[(fi, str(v[0] if isinstance(v, (tuple, list)) else v))] += 1
   res["duplicate_rendered"] = sum(n > 1 for n in shown.values())
   res["duplicate_drawn_raw"] = sum(n > 1 for n in counts.values())
   res["outfield_goalkeeper_rendered"] = len(gk)
   scores[g][tag] = res
   print(g, tag, {k: v for k, v in res.items() if k != "wrong"}, "wrong", len(res["wrong"]), flush=True)
  b, c = scores[g]["dfd57c9"], scores[g]["f8ce8e5"]
  bw = {(w["id"], str(w.get("drawn"))) for w in b["wrong"]}
  c["new_wrong"] = [w for w in c["wrong"] if (w["id"], str(w.get("drawn"))) not in bw]
  print(g, "new wrong", c["new_wrong"], flush=True)
  floors = {"dn": (82.7, 57.3), "mc": (94.0, 62.2)}[g]
  if float(c["precision"]) < floors[0]: problems.append(f"{g} precision {c['precision']}")
  if float(c["coverage"]) < floors[1]: problems.append(f"{g} coverage {c['coverage']}")
  for k in ("precision", "coverage"):
   if c[k + "_num"] / c[k + "_den"] < b[k + "_num"] / b[k + "_den"]:
    problems.append(f"{g} {k} below dfd57c9")
  if g == "mc" and c["corrections_passed"] < 17: problems.append("mc corrections")
  if c["new_wrong"]: problems.append(f"{g} new wrong names")
  if c["fourteen_as_four"]: problems.append(f"{g} 14 as 4")
  if c["duplicate_rendered"]: problems.append(f"{g} duplicate rendered names")

save(run / "scores.json", dict(scores=scores, dn_label_correction=fl["dn_label_correction"], problems=problems))
S["score_problems"] = problems
persist()
print("DONE", run, "problems", problems)
