import json, subprocess, time
from pathlib import Path
from common10 import *

Q = Path(S["gate"])
run = Path(new(setup("mc")[1], "mc", "issue10_film_eval"))
previous = load(S["manifest"]) if S.get("manifest") and S.get("manifest_runs", S["runs"]) == S["runs"] else {}
renderer = M / "_pipeline/src/render_overlay.py"
assert md5(renderer) == "67e407606fe334b0c8106da418145b34"
oldman = load(PROMOTED["manifest"])
ex = load(Q / "example_inputs.json")
cfg = load(Q / "promotion_qa_config.json")
videos = {"dn": AI / "Tam vs DelNorte Q2.mp4", "mc": M / "_pipeline/tam_vs_mc_q1_30fps.mp4"}
CROPS = [
 dict(id="dn_1530_ava", game="dn", frame=1530, tid=803),
 dict(id="dn_1560_ava", game="dn", frame=1560, tid=803),
 dict(id="dn_1590_ava", game="dn", frame=1590, tid=48),
 dict(id="dn_1562_ava", game="dn", frame=1562, tid=803),
]
def merge(ranges):
 out = []
 for a, b in sorted(ranges):
  if out and a <= out[-1][1] + 1:
   out[-1][1] = max(out[-1][1], b)
  else:
   out.append([a, b])
 return out

manifest = {}
for g in ("dn", "mc"):
 root = ROOTS[g]
 bp, cp = paths(g, BASE_RUN[g]), paths(g, S["runs"][g])
 B, C = load(bp["tracks"]), load(cp["tracks"])
 bf = {f["win_frame"]: f for f in B["frames"]}
 cf = {f["win_frame"]: f for f in C["frames"]}
 same_globals = {k: v for k, v in B.items() if k != "frames"} == {k: v for k, v in C.items() if k != "frames"}
 same_ball = md5(bp["ball"]) == md5(cp["ball"])
 changed = {i for i in set(bf) | set(cf) if bf.get(i) != cf.get(i)}
 del B, C, bf, cf
 old_after = [c for c in oldman[g]["clips"] if c["tag"] == "after"]

 with heavy("issue10-render-" + g):
  _, wg = setup(g)
  ro = new(wg, g, "issue10_clips_" + g)

  def render(tag, a, b):
   p = bp if tag == "before" else cp
   out = ro / f"{g}_{tag}_{a:05d}_{b:05d}.mp4"
   cmd = [PY, "-B", str(renderer), "--video", str(videos[g]), "--tracks", p["tracks"], "--ball", p["ball"],
          "--homography", "_pipeline/pitch_H.npz", "--player-profiles", "_pipeline/player_profiles.json",
          "--out", str(out), "--out-size", "1920x1080", "--preset", "fast", "--crf", "16",
          "--start", str(a), "--end", str(b), "--keep-audio", "--title", "issue10 " + tag, "--run-dir", str(ro)]
   if g == "mc":
    cmd += ["--stats-json", str(M / "_pipeline/match_stats_hud.json")]
   r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=env_for(ro))
   if r.returncode:
    raise RuntimeError(r.stdout[-2000:] + "\n" + r.stderr[-3000:])
   labels = Path(str(out) + ".labels.json")
   got = sorted(map(int, load(labels)["frames"]))
   assert got and got[0] == a and got[-1] == b, (out, got[:1], got[-1:])
   return dict(tag=tag, start=a, end=b, path=str(out), labels=str(labels))

  after = []
  for c in old_after:
   a, b = c["start"], c["end"]
   if same_globals and same_ball and not any(a <= i <= b for i in changed) and Path(c["path"]).exists():
    after.append(dict(c, reused_identical_input=True))
   else:
    after.append(render("after", a, b))

  extra = []
  gc = [c for c in CROPS if c["game"] == g]
  for c in load(S["v14_" + g])["cases"]:
   if c.get("source") == "Ed 30 Dec 2026, bug board #10" and c.get("stage", "final") == "final":
    for check in c["checks"]:
     if "expect_number" in check or "expect_named_one_of" in check:
      extra.append(tuple(check.get("frames") or c["frames"]))
  before_ranges = [tuple(x) for x in merge([(max(0, c["frame"] - 2), c["frame"] + 2) for c in gc])]
  before_ranges += [tuple(c["frames"]) for c in load(S["v14_" + g])["cases"] if c.get("require_film_label")]
  before_ranges = [tuple(x) for x in merge(before_ranges)]
  extra += before_ranges
  for c in previous.get(g, {}).get("clips", []):
   if c["tag"] == "after" and not any(x["path"] == c["path"] for x in after):
    after.append(dict(c, reused_identical_input=True))
  for a, b in merge(extra):
   cursor = a
   while cursor <= b:
    covering = [c for c in after if c["start"] <= cursor <= c["end"]]
    if covering:
     cursor = max(c["end"] for c in covering) + 1
     continue
    following = [c["start"] for c in after if cursor < c["start"] <= b]
    stop = min(following) - 1 if following else b
    after.append(render("after", cursor, stop))
    cursor = stop + 1
  before = []
  for a, b in before_ranges:
   prev = next((c for c in previous.get(g, {}).get("clips", [])
                if c["tag"] == "before" and c["start"] == a and c["end"] == b), None)
   before.append(prev if prev else render("before", a, b))
 manifest[g] = dict(run=str(ro), clips=before + after)
 print(g, "after clips", len(after), "rendered", sum(not c.get("reused_identical_input") for c in after),
       "reused identical", sum(bool(c.get("reused_identical_input")) for c in after), "before", len(before), flush=True)

mp = run / "manifest.json"
save(mp, manifest)
S["manifest"] = str(mp)
S["manifest_runs"] = dict(S["runs"])
S["film_eval"] = str(run)
persist()

pq = mod(Q / "promotion_qa_gate.py", "pq26film")
info = load(AI / "_leon_issue23/latest_runs.json")
film, problems_all = {}, []
for g in ("dn", "mc"):
 film[g] = {}
 root = ROOTS[g]
 x = ex[g]
 v14 = load(S["v14_" + g])
 v14["cases"] = [c for c in v14["cases"] if c.get("stage", "final") == "final"]
 save(run / f"{g}_v14_final_cases.json", v14, "mc")
 p = paths(g, S["runs"][g])
 with heavy("issue10-film-gate-" + g):
  for ver, cases in (("v8", x["cases"]), ("v9", info["v9_" + g]),
                     ("v10", str(M / f"regression_cases_v10_issue8_20261229_223345/{g}_regression_cases_v10_issue8.json")),
                     ("v11", str(M / f"regression_cases_v11_issue26_20261229_233435/{g}_regression_cases_v11_issue26.json")),
                     ("v12", S["v12_" + g]), ("v13", S["v13_" + g]), ("v14", S["v14_" + g])):
   out = run / f"{g}_{ver}_rendered_film_gate.json"
   cmd = [PY, "-B", str(Q / "clip_film_gate.py"), "--manifest", str(mp), "--tag", "after", "--game", g,
          "--gate", str(Q / "rendered_film_gate.py"), "--", "--game", g, "--video", x["video"],
          "--tracks", p["tracks"], "--drawn", p["drawn"], "--cases", cases,
          "--eval-dir", str(Path(cfg["qa_gate"]).parent), "--roster-root", str(root),
          "--out", str(out), "--run-dir", str(run)]
   if g == "mc":
    cmd += ["--mc-root", str(root)]
   for c in manifest[g]["clips"]:
    if c["tag"] == "after":
     cmd += ["--label-layout", c["labels"]]
   r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=env_for(run))
   d = load(out) if out.exists() else {}
   fp = list(pq.evaluate_film(g, d, cfg["required"][g]))
   missing = [l for l in r.stdout.splitlines() if l.startswith("clip wrapper:")]
   if missing != ["clip wrapper: frames requested but not in any clip: []"]:
    fp += missing or ["missing wrapper output"]
   if r.returncode and not fp:
    fp.append(f"exit {r.returncode}: {r.stderr[-1000:]}")
   allowed = {(e["check"], e["id"], e["tracking"]) for e in load(Q / "rendered_film_known_failures.json")["known_failures"] if e["game"] == g}
   known = d.get("known_failures", [])
   unexpected = [k for k in known if (k.get("check"), k.get("id"), k.get("tracking")) not in allowed]
   if unexpected:
    fp.append(str(unexpected))
   if d.get("status") != "PASS" and not fp:
    fp.append(f"film status {d.get('status')}")
   px = d.get("pixels", [])
   film[g][ver] = dict(status=d.get("status"), exit=r.returncode, report=str(out), known_failures=known,
                       blocking_failures=d.get("blocking_failures"), pixels_passed=sum(q.get("status") == "pass" for q in px),
                       pixels_total=len(px), problems=fp)
   print(g, ver, d.get("status"), "pixels", film[g][ver]["pixels_passed"], "/", len(px),
         "known", [k["id"] for k in known], "problems", fp, flush=True)
   problems_all += [f"{g} {ver}: {q}" for q in fp]

assert md5(Q / "rendered_film_known_failures.json") == md5(WT / "tools/rendered_film_known_failures.json")
save(run / "film_summary.json", dict(film=film, problems=problems_all))
S["film_problems"] = problems_all
persist()
print("DONE", problems_all)
