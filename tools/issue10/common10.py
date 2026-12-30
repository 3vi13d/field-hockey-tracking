import sys, os, json, pickle, importlib.util
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, "/Users/edcortis/fieldhockey/AI/_leon_lhoe164/v2")
from h import *

W = AI / "_leon_issue10"
WT = W / "wt"
M = ROOTS["mc"]
DN = ROOTS["dn"]
P9 = json.loads((AI / "_leon_issue28/promoted28.json").read_text())

def load(p):
 return json.loads(Path(p).read_text())

STATE = W / "eval_state10.json"
S = load(STATE)
PROMOTED = dict(gate=P9["gate"], manifest=S["previous_manifest"])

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

BASE_RUN = {g: Path(S["base_runs"][g]) for g in ("dn", "mc")}

def paths(g, r):
 u = Path(r) / "umpire"
 return dict(drawn=str(u / f"{g}_umpire_drawn.pkl"), tracks=str(u / f"tracks_local_{g}_umpire.json"),
             ball=str(u / "ball_plausibility.json"))

CAND = S["commit"]

def versions(g):
 return {"9092677": BASE_RUN[g], CAND: Path(S["runs"][g])}

def drawn_map(p):
 d = pickle.load(open(p, "rb"))
 return d["drawn"] if isinstance(d, dict) and "drawn" in d else d

