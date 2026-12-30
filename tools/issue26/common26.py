import sys, os, json, pickle, importlib.util
from pathlib import Path
sys.path.insert(0, "/Users/edcortis/fieldhockey/AI/_leon_lhoe164/v2")
from h import *

W = AI / "_leon_issue26"
WT = W / "wt"
M = ROOTS["mc"]
DN = ROOTS["dn"]
os.environ["FHT_DUP3SD_B_CONFIG"] = str(M / "issue8_role_prior_code_20261229_230008/configs/dup3sd_b.local.json")

def load(p):
    return json.loads(Path(p).read_text())

S = load(W / "state26.json")
def persist():
    (W / "state26.json").write_text(json.dumps(S, indent=1))

def mod(p, n):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m

def save(p, d, g="mc"):
    _, wg = setup(g)
    wg.set_run_dir(str(Path(p).parent))
    wg.dump_json(d, str(p), indent=1, default=str)

PROMOTED = load(AI / "_leon_issue8/promotion8_paths.json")
BASE_RUN = {
    "dn": DN / "speed_issue8_role_prior_20261229_222955/candidate_1",
    "mc": M / "speed_issue8_role_prior_20261229_223042/candidate_1",
}

def paths(g, r):
    u = Path(r) / "umpire"
    return dict(drawn=str(u / f"{g}_umpire_drawn.pkl"), tracks=str(u / f"tracks_local_{g}_umpire.json"),
                ball=str(u / "ball_plausibility.json"))

def versions(g):
    return {"dfd57c9": BASE_RUN[g], "f8ce8e5": Path(S["runs"][g])}

def drawn_map(p):
    d = pickle.load(open(p, "rb"))
    return d["drawn"] if isinstance(d, dict) and "drawn" in d else d
