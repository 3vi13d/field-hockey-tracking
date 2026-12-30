from common10 import *

manifest = load(S["manifest"])
cache = {}

def labels(tag, fi):
 out = []
 found = False
 for c in manifest["dn"]["clips"]:
  if c["tag"] == tag and c["start"] <= fi <= c["end"]:
   if c["labels"] not in cache:
    cache[c["labels"]] = load(c["labels"])["frames"]
   frame = cache[c["labels"]].get(str(fi))
   if frame is not None:
    found = True
    for l in frame:
     if l not in out:
      out.append(l)
 return out if found else None

result = {}
for tag in ("before", "after"):
 result[tag] = []
 for c in load(S["v14_dn"])["cases"]:
  req = c.get("require_film_label")
  if not req:
   continue
  frames = []
  for fi in range(c["frames"][0], c["frames"][1] + 1):
   ls = labels(tag, fi)
   count = None if ls is None else sum(l[0] in req["track_ids"] and l[-1] == req["text"] for l in ls)
   frames.append(dict(frame=fi, rendered_labels=count, covered=ls is not None))
  result[tag].append(dict(id=c["id"], status="pass" if all(f["rendered_labels"] == 1 for f in frames) else "fail", frames=frames))
print(json.dumps(result), flush=True)
run = Path(new(setup("mc")[1], "mc", "issue10_film_labels"))
save(run / "labels.json", result)
S["label_check"] = str(run / "labels.json")
persist()
assert all(c["status"] == "pass" for c in result["after"]), "candidate missing rendered Ava labels"
assert all(c["status"] == "fail" for c in result["before"]), "baseline should fail rendered Ava cases"
print("DONE")
