import json,subprocess
from pathlib import Path
from common26 import *
Q=Path(S["gate"])
V10={g:M/f"regression_cases_v10_issue8_20261229_223345/{g}_regression_cases_v10_issue8.json" for g in ("dn","mc")}
_,wg=setup("mc")
v11=new(wg,"mc","regression_cases_v11_issue26")
add={"dn":[],"mc":[dict(id="mc_0027_chloe_22_t1168_pan_reentry",moment="00:27-00:31",frames=[821,933],
 checks=[dict(id="t1168_22",track_ids=[1168],ref_frame=850,expect_number="22",expect_name="Chloe Arwin",
 expect_team="A",min_share=.8,include_duplicates=True,side="A")],
 source="Ed 29 Dec 2026, bug board #26",
 note="Chloe Arwin #22 leaves at the right edge and re-enters there after a camera pan; frames 821-933 of track 1168 must be Chloe Arwin.")]}
S["v11_dir"]=str(v11)
for g in ("dn","mc"):
 src=V10[g];d=load(src)
 existing={c["id"] for c in d["cases"]}
 assert not existing.intersection(c["id"] for c in add[g])
 d["cases"].extend(add[g])
 d.update(case_version="v11_issue26",previous_cases=str(src),previous_cases_md5=md5(src))
 p=v11/f"{g}_regression_cases_v11_issue26.json";save(p,d)
 assert load(p)["cases"][:len(load(src)["cases"])]==load(src)["cases"]
 S["v11_"+g]=str(p)
persist()
run=Path(S["eval"])

reg={}
for g in ("dn","mc"):
 with heavy("issue26-regression-"+g):
  root,wg=setup(g)
  out=new(wg,g,"issue26_regression_"+g)
  cmd=[PY,"-B",str(Q/"pre_delivery/eval_dn_regression_cases_v8.py")]
  for tag,r in versions(g).items():
   p=paths(g,r);cmd += ["--version",f'{tag}={p["drawn"]}:{p["tracks"]}',"--ball",f'{tag}={p["ball"]}']
  cmd += ["--baseline","dfd57c9","--cases",S["v11_"+g],"--root",str(root)]
  p=subprocess.run(cmd,cwd=root,capture_output=True,text=True,env=env_for(out))
  if p.returncode:raise RuntimeError(p.stdout[-3000:]+"\n"+p.stderr[-5000:])
  files=list(Path(out).glob("*_results.json"))
  result=load(files[0])
  print(g,"regression",out,flush=True)
  print(p.stdout[-1800:],flush=True)
  def normalize(x):
   return {r["id"]:r for r in x} if isinstance(x,list) else x
  results={tag:normalize(v) for tag,v in result["results"].items()}
  cand=results["f8ce8e5"]
  item=dict(folder=str(out),file=str(files[0]),totals={},comparisons={})
  oldids={c["id"] for c in load(V10[g])["cases"]}
  for tag,rr in results.items():
   item["totals"][tag]=dict(v11=f'{sum(r["status"]=="pass" for r in rr.values())}/{len(rr)}',
     v10=f'{sum(r["status"]=="pass" for k,r in rr.items() if k in oldids)}/{len(oldids)}')
  rank={"pass":2,"partial":1,"fail":0,"absent":-1}
  for base in ("dfd57c9",):
   worse=[];better=[];fewer=[]
   for cid,c in cand.items():
    b=results[base][cid]
    if rank[c["status"]]<rank[b["status"]]:worse.append(dict(id=cid,base=b["status"],candidate=c["status"]))
    elif rank[c["status"]]>rank[b["status"]]:better.append(dict(id=cid,base=b["status"],candidate=c["status"]))
    bc={x["id"]:x for x in b.get("checks",[])}
    for x in c.get("checks",[]):
     y=bc.get(x["id"])
     if y and rank.get(x["status"],-2)>=rank.get(b["status"],-2):
      pass
     if y and (rank[x["status"]]<rank[y["status"]] or x.get("frames_ok",0)<y.get("frames_ok",0)):
      fewer.append(dict(case=cid,check=x["id"],base=[y["status"],y.get("frames_ok"),y.get("frames_present")],
                       candidate=[x["status"],x.get("frames_ok"),x.get("frames_present")]))
   item["comparisons"][base]=dict(worse=worse,better=better,check_decreases=fewer)
  item["new_cases"]=[dict(id=c["id"],base=results["dfd57c9"][c["id"]]["status"],candidate=cand[c["id"]]["status"],
      checks=[{k:x.get(k) for k in ("id","frames_present","frames_ok","drawn")} for x in cand[c["id"]].get("checks",[])]) for c in add[g]]
  item["trade_off"]=result.get("trade_off")
  reg[g]=item
  print(json.dumps(item),flush=True)
save(run/"regression_summary.json",reg)
persist()
print("DONE",run)