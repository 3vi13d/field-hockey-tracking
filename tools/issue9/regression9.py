
import json, subprocess, copy
from pathlib import Path
from collections import Counter
from common9 import *

Q = Path(S["gate"])
run = Path(S["eval"])
SINGLES = list("123456789")

def case(cid, tid, a, b, ref, stage=None, **check):
 c = dict(id=cid, moment=f"{int(a/30)//60:02d}:{int(a/30)%60:02d}", frames=[a,b],
          checks=[dict(id=f"t{tid}", track_ids=[tid], ref_frame=ref, side="A", **check)],
          source="Ed 30 Dec 2026, bug board #9")
 if stage:
  c["stage"] = stage
 return c

add = {
 "dn": [
  case("dn_0051_t702_single_digit_stage_4",702,1514,1608,1566,"single_digit",expect_number="4",min_share=1.0),
  case("dn_0320_t182_unreadable_remains_unnamed",182,5733,6378,5928,forbid_numbers=SINGLES),
  case("dn_0320_t182_unreadable_single_digit_stage",182,5733,6378,5928,"single_digit",forbid_numbers=SINGLES),
  case("dn_0522_t330_shadowed_opposition_unnamed",330,9667,9851,9700,forbid_numbers=SINGLES),
  case("dn_0522_t330_shadowed_opposition_single_digit_stage",330,9667,9851,9700,"single_digit",forbid_numbers=SINGLES),
  case("dn_0716_t480_ella_2_narrow_box",480,13083,13665,13300,expect_number="2",min_share=.8),
  case("dn_0101_t842_preserved_2",842,1844,2031,1900,expect_number="2",min_share=.8),
  case("dn_0407_t258_preserved_3",258,7423,7716,7500,expect_number="3",min_share=.8),
  case("dn_0356_t1188_preserved_2",1188,7094,7246,7150,expect_number="2",min_share=.8),
 ],
 "mc": [
  case("mc_1021_t744_preserved_2",744,18640,19159,18800,expect_number="2",min_share=.8),
  case("mc_1329_t915_preserved_5",915,24252,24293,24270,expect_number="5",min_share=.8),
 ]
}

_,wg=setup("mc")
v12=Path(new(wg,"mc","regression_cases_v12_issue9"))
S["v12_dir"]=str(v12)
for g in ("dn","mc"):
 src=M/f"regression_cases_v11_issue26_20261229_233435/{g}_regression_cases_v11_issue26.json"
 original=load(src); d=copy.deepcopy(original)
 assert not {c["id"] for c in d["cases"]}.intersection(c["id"] for c in add[g])
 d["cases"].extend(add[g])
 d.update(case_version="v12_issue9",previous_cases=str(src),previous_cases_md5=md5(src),
          stage_note="Cases with stage single_digit are evaluated on dup3sd_b_{game}.pkl by tools/issue9/regression9.py; all other cases use final output.")
 p=v12/f"{g}_regression_cases_v12_issue9.json"
 save(p,d,"mc")
 assert load(p)["cases"][:len(original["cases"])] == original["cases"]
 S["v12_"+g]=str(p)
persist()

reg={}
rank={"pass":2,"partial":1,"fail":0,"absent":-1}
for g in ("dn","mc"):
 d=load(S["v12_"+g])
 results={tag:{} for tag in versions(g)}
 folders=[]
 with heavy("issue9-regression-"+g):
  root,wg=setup(g)
  for stage in ("final","single_digit"):
   subset=copy.deepcopy(d)
   subset["cases"]=[c for c in d["cases"] if c.get("stage","final")==stage]
   if not subset["cases"]: continue
   out=Path(new(wg,g,f"issue9_regression_{g}_{stage}"))
   if stage=="final":
    cp=Path(S["v12_"+g])
   else:
    cp=out/f"{g}_single_digit_cases.json"
    save(cp,subset,g)
   cmd=[PY,"-B",str(Q/"pre_delivery/eval_dn_regression_cases_v8.py")]
   for tag,r in versions(g).items():
    p=paths(g,r)
    drawn=p["drawn"] if stage=="final" else str(Path(r)/f"dup3sd_b_{g}.pkl")
    tracks=p["tracks"] if stage=="final" else str(root/"v5/tracks_cleaned_v5.json")
    cmd += ["--version",f'{tag}={drawn}:{tracks}',"--ball",f'{tag}={p["ball"]}']
   cmd += ["--baseline","aa3597c","--cases",str(cp),"--root",str(root)]
   p=subprocess.run(cmd,cwd=root,capture_output=True,text=True,env=env_for(out))
   if p.returncode: raise RuntimeError(p.stdout[-3000:]+"\n"+p.stderr[-5000:])
   files=list(Path(out).glob("*_results.json"))
   result=load(files[0]); folders.append(str(files[0]))
   for tag,v in result["results"].items():
    results[tag].update(v if isinstance(v,dict) else {r["id"]:r for r in v})
 b,c=results["aa3597c"],results["a7cef00"]
 assert set(c)=={x["id"] for x in d["cases"]}
 worse=[]; better=[]; decreases=[]
 for cid,x in c.items():
  y=b[cid]
  if rank[x["status"]]<rank[y["status"]]: worse.append(cid)
  if rank[x["status"]]>rank[y["status"]]: better.append(cid)
  old={k["id"]:k for k in y.get("checks",[])}
  for k in x.get("checks",[]):
   o=old.get(k["id"])
   if o and (rank[k["status"]]<rank[o["status"]] or k.get("frames_ok",0)<o.get("frames_ok",0)):
    decreases.append(dict(case=cid,check=k["id"],base=[o["status"],o.get("frames_ok")],candidate=[k["status"],k.get("frames_ok")]))
 new_cases=[dict(id=x["id"],base=b[x["id"]]["status"],candidate=c[x["id"]]["status"],
           checks=[{k:z.get(k) for k in ("frames_present","frames_ok","drawn","status")} for z in c[x["id"]].get("checks",[])]) for x in add[g]]
 reg[g]=dict(files=folders,totals={t:f'{sum(r["status"]=="pass" for r in rr.values())}/{len(rr)}' for t,rr in results.items()},
             worse=worse,better=better,check_decreases=decreases,new_cases=new_cases)
 print(g,json.dumps(reg[g],default=str),flush=True)
save(run/"regression_summary.json",reg)
print("DONE")
