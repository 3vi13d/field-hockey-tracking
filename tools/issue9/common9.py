
import sys, os, json, pickle, importlib.util
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, "/Users/edcortis/fieldhockey/AI/_leon_lhoe164/v2")
from h import *

W = AI / "_leon_issue9"
WT = W / "wt"
M = ROOTS["mc"]
DN = ROOTS["dn"]
PROMOTED26 = json.loads((AI / "_leon_issue26/promoted26.json").read_text())

def load(p):
 return json.loads(Path(p).read_text())

old = load(AI / "_leon_issue8/promotion8_paths.json")
p26 = load(AI / "_leon_issue26/promotion26_paths.json")
PROMOTED = dict(old, manifest=p26["manifest"], gate=PROMOTED26["gate"])
STATE = W / "eval_state9.json"
if STATE.exists():
 S = load(STATE)
else:
 S = load(W / "state9_guarded.json")
 S["base_code"] = PROMOTED26["code"]
 S["gate"] = PROMOTED26["gate"]

def persist():
 STATE.write_text(json.dumps(S, indent=1, default=str))

def mod(p, n):
 s = importlib.util.spec_from_file_location(n, p)
 m = importlib.util.module_from_spec(s)
 s.loader.exec_module(m)
 return m

def save(p, d, g="mc"):
 _, wg = setup(g)
 wg.set_run_dir(str(Path(p).parent))
 wg.dump_json(d, str(p), indent=1, default=str)

BASE_RUN = {
 "dn": DN / "issue26_candidate_dn_20261229_235427/candidate_1",
 "mc": M / "issue26_candidate_mc_20261229_235419/candidate_1",
}

def paths(g, r):
 u = Path(r) / "umpire"
 return dict(drawn=str(u / f"{g}_umpire_drawn.pkl"), tracks=str(u / f"tracks_local_{g}_umpire.json"),
             ball=str(u / "ball_plausibility.json"))

def versions(g):
 return {"aa3597c": BASE_RUN[g], "a7cef00": Path(S["runs"][g])}

def drawn_map(p):
 d = pickle.load(open(p, "rb"))
 return d["drawn"] if isinstance(d, dict) and "drawn" in d else d
