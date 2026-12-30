import os, json, subprocess, time
from pathlib import Path
from common9 import *

def pct(vals, p):
 s = sorted(vals)
 idx = (len(s) - 1) * p
 lo = int(idx)
 hi = min(lo + 1, len(s) - 1)
 return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 4)

base, code = Path(S["base_code"]), Path(S["code"])
for f in ("single_digit_width.py", "apply_dup3sd_b.py", "run_name_drop_kit.py"):
 assert md5(code / "src" / f) == md5(WT / "src" / f)
assert md5(code / "chain/run_name_drop_kit.py") == md5(WT / "src/run_name_drop_kit.py")
wrapper = Path(__file__).with_name("timed_chain9.py")
timing, problems = {}, []
for g in ("dn", "mc"):
 root, wg = setup(g)
 lk = root / ("kit_team_lookup_20261229_130513/dn_kit_team_lookup.pkl" if g == "dn"
              else "kit_team_lookup_20261229_130517/mc_kit_team_lookup.pkl")
 runs = []
 with heavy("issue9-timing-" + g):
  bd = new(wg, g, "speed_issue9_digit_width")
  for r in range(1, 6):
   order = [("base", base), ("candidate", code)]
   if r % 2 == 0:
    order.reverse()
   for variant, c in order:
    rd = bd / f"{variant}_{r}"
    os.mkdir(rd)
    t = time.perf_counter()
    p = subprocess.run([PY, "-B", str(wrapper), g, str(rd), str(c / f"{g}_game_config.json"), str(c), "1", str(lk)],
                       capture_output=True, text=True)
    wall = time.perf_counter() - t
    if p.returncode:
     raise RuntimeError(p.stdout[-2000:] + "\n" + p.stderr[-4000:])
    lines = p.stdout.splitlines()
    ex = [float(l.split()[1]) for l in lines if l.startswith("EXTRA ")][0]
    nct = [float(l.split()[1]) for l in lines if l.startswith("NC_TIME ")]
    assert len(nct) == 1, nct
    expected = paths(g, BASE_RUN[g] if variant == "base" else S["runs"][g])["drawn"]
    identical = md5(rd / "umpire" / f"{g}_umpire_drawn.pkl") == md5(expected)
    if not identical:
     problems.append(f"{g} {variant}_{r}: drawn output differs from scored output")
    stages = {}
    for key, prefix in (("single_digit", "SINGLE_DIGIT_TIME "), ("folded_chain", "FOLDED_TIME ")):
     vals = [float(l.split()[1]) for l in lines if l.startswith(prefix)]
     assert len(vals) == 1, (key, vals)
     stages[key] = round(vals[0], 4)
    runs.append(dict(round=r, variant=variant, chain_wall=round(wall, 4), rules_umpire=ex,
                     name_conservation=round(nct[0], 4), identical=identical, **stages))
 summary = {}
 for metric in ("chain_wall", "rules_umpire", "single_digit", "folded_chain"):
  b = [x[metric] for x in runs if x["variant"] == "base"]
  c = [x[metric] for x in runs if x["variant"] == "candidate"]
  ok = pct(c, .95) <= pct(b, .95) * 1.05
  summary[metric] = dict(base=dict(p50=pct(b, .5), p95=pct(b, .95)),
                         candidate=dict(p50=pct(c, .5), p95=pct(c, .95)),
                         limit_p95=round(pct(b, .95) * 1.05, 4),
                         p95_change_pct=round((pct(c, .95) / pct(b, .95) - 1) * 100, 2), pass_p95=ok)
  if not ok:
   problems.append(f"{g} {metric} p95 over +5%")
 save(bd / "timing.json", dict(game=g, base=str(base), candidate=str(code), summary=summary, runs=runs), g)
 timing[g] = dict(dir=str(bd), summary=summary)
 print(g, bd, json.dumps(summary), flush=True)

S["timing"] = timing
S["timing_problems"] = problems
persist()
print("DONE", problems)
