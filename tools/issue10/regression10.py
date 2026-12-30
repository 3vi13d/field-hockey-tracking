import json, subprocess, copy
from pathlib import Path
from common10 import *

Q = Path(S["gate"])
run = Path(S["eval"])

def check(tid, ref, **kw):
 return dict(id=f"t{tid}", track_ids=tid if isinstance(tid, list) else [tid], ref_frame=ref, side="A", **kw)

def case(cid, a, b, checks):
 return dict(id=cid, moment=f"{int(a/30)//60:02d}:{int(a/30)%60:02d}", frames=[a, b],
             checks=checks, source="Ed 30 Dec 2026, bug board #10")

B = {f["win_frame"]: {t["track_id"]: t for t in f["tracks"]}
     for f in load(paths("dn", BASE_RUN["dn"])["tracks"])["frames"]}

def ava(cid, a, b):
 refs = {}
 for fi in range(a, b + 1):
  ts = [B[fi][t] for t in (48, 803) if t in B[fi] and B[fi][t].get("conf", 1) > 0]
  assert ts, fi
  refs[str(fi)] = max(ts, key=lambda t: t.get("conf", 0))["bbox"]
 c = case(cid, a, b, [check([48, 803], a, expect_number="14", expect_name="Ava Lanigan",
                          expect_team="A", min_share=1.0, reference_boxes=refs)])
 c["require_film_label"] = dict(track_ids=[48, 803], text="#14 Ava Lanigan")
 return c

add = {
 "dn": [
  ava("dn_0052_f1560_ava_must_be_drawn", 1560, 1560),
  ava("dn_0052_f1562_ava_must_be_drawn", 1562, 1562),
  ava("dn_0053_f1587_1595_ava_must_be_drawn", 1587, 1595),
  case("dn_0051_ava_already_drawn_once", 1530, 1530,
       [check([48, 803], 1530, expect_number="14", expect_name="Ava Lanigan", expect_team="A", min_share=1.0, include_duplicates=True)]),
 ],
 "mc": [],
}

_, wg = setup("mc")
v14 = Path(new(wg, "mc", "regression_cases_v14_issue10"))
S["v14_dir"] = str(v14)
for g in ("dn", "mc"):
 src = Path(S["v13_" + g])
 original = load(src)
 d = copy.deepcopy(original)
 assert not {c["id"] for c in d["cases"]}.intersection(c["id"] for c in add[g])
 d["cases"].extend(add[g])
 d.update(case_version="v14_issue10", previous_cases=str(src), previous_cases_md5=md5(src))
 p = v14 / f"{g}_regression_cases_v14_issue10.json"
 save(p, d, "mc")
 assert load(p)["cases"][:len(original["cases"])] == original["cases"]
 S["v14_" + g] = str(p)
persist()

reg = {}
rank = {"pass": 2, "partial": 1, "fail": 0, "absent": -1}
for g in ("dn", "mc"):
 with heavy("issue10-regression-" + g):
  root, wg = setup(g)
  out = Path(new(wg, g, f"issue10_regression_{g}"))
  cmd = [PY, "-B", str(Q / "pre_delivery/eval_dn_regression_cases_v8.py")]
  for tag, r in versions(g).items():
   p = paths(g, r)
   cmd += ["--version", f'{tag}={p["drawn"]}:{p["tracks"]}', "--ball", f'{tag}={p["ball"]}']
  cmd += ["--baseline", "9092677", "--cases", S["v14_" + g], "--root", str(root)]
  p = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=env_for(out))
  if p.returncode:
   raise RuntimeError(p.stdout[-3000:] + "\n" + p.stderr[-5000:])
  files = list(out.glob("*_results.json"))
  result = load(files[0])
  results = {t: ({r["id"]: r for r in v} if isinstance(v, list) else v) for t, v in result["results"].items()}
  b, c = results["9092677"], results[CAND]
  worse, better = [], []
  for cid, x in c.items():
   y = b[cid]
   if rank[x["status"]] < rank[y["status"]]:
    worse.append(cid)
   if rank[x["status"]] > rank[y["status"]]:
    better.append(cid)
   old = {k["id"]: k for k in y.get("checks", [])}
   for k in x.get("checks", []):
    o = old.get(k["id"])
    if o and (rank[k["status"]] < rank[o["status"]] or k.get("frames_ok", 0) < o.get("frames_ok", 0)) and cid not in worse:
     worse.append(cid)
  added = [dict(id=x["id"], frames=x["frames"], base=b[x["id"]]["status"], candidate=c[x["id"]]["status"]) for x in add[g]]
  reg[g] = dict(file=str(files[0]), totals={t: f'{sum(r["status"]=="pass" for r in rr.values())}/{len(rr)}' for t, rr in results.items()},
                worse=worse, better=better, new_cases=added)
  print(g, json.dumps(reg[g]), flush=True)
save(v14 / "regression_summary.json", reg)
print("DONE")
