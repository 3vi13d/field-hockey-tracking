"""Offline lost-name carries on top of v6.19.

Usage:
  lookup_lost.py ROOT GAME SOURCE_CACHE V6_19_LOOKUP BASE_DRAWN \
      --bands BANDS_NPZ --cluster-model MODEL_JSON --kit-drawn KIT_DRAWN_PKL \
      [--kit-gate lookup_gate.py] [--run-dir DIR]

All input paths are given on the command line. By default the v6.16d kit lookup
decisions are computed by src/kit_block_fast.py. --kit-gate runs a custom kit lookup
script instead. Its piece decisions mark boxes whose kit decision rejected team A;
those boxes are never used as a carry target.
"""
import argparse
import os, sys, json, pickle, time, types

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root")
    ap.add_argument("game")
    ap.add_argument("source_cache")
    ap.add_argument("v6_19_lookup")
    ap.add_argument("base_drawn")
    ap.add_argument("--bands", required=True, help="kit band rows saved by the offline pass (npz)")
    ap.add_argument("--cluster-model", required=True, help="saved shirt and sock cluster model (json)")
    ap.add_argument("--kit-drawn", required=True, help="drawn output with piece_of, used for the kit piece decisions")
    ap.add_argument("--kit-gate", default=None,
                    help="custom v6.16d kit lookup script (default: the fast built-in lookup)")
    ap.add_argument("--run-dir", default=None)
    return ap.parse_args(argv)


A_ = parse_args()
ROOT = os.path.abspath(A_.root)
GAME, SOURCE, LOOKUP, BASE = A_.game, A_.source_cache, A_.v6_19_lookup, A_.base_drawn
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import safe_output as wg
run = wg.begin_run(ROOT, "v6_19c_lookup", argv=[sys.argv[0]] + (["--run-dir", A_.run_dir] if A_.run_dir else []))
import crossing_correction as core
import lost_name_carry as lost

def load(p):
    with open(p, "rb") as f:
        return pickle.load(f)

def kit_blocked(D, gate, bands, model, kit_drawn):
    """Apply the existing v6.16d kit decisions, including to previously unnamed pieces."""
    if gate is None:
        import kit_block_fast
        return kit_block_fast.kit_blocked(D, bands, model, kit_drawn)
    if not os.path.isfile(gate):
        raise FileNotFoundError(f"kit lookup script missing: {gate}")
    with open(gate) as f:
        src = f.read()
    marker = "new = dict(drawn)"
    if marker not in src:
        raise ValueError("v6.16d kit lookup has changed")
    src = src[:src.index(marker)]
    argv = sys.argv
    stub = types.ModuleType("safe_output")
    stub.begin_run = lambda *a, **k: None
    try:
        sys.modules["safe_output"] = stub
        sys.argv = [gate, bands, model, kit_drawn, "", ""]
        ns = {"__file__": gate}
        exec(compile(src, gate, "exec"), ns)
    finally:
        sys.modules["safe_output"] = wg
        sys.argv = argv
    out = set()
    for i, dec in ns["piece_dec"].items():
        if not ns["confirmed"](*dec):
            p = D["pieces"][i]
            out.update((f, p["tid"]) for f in p["frames"])
    return out

t0 = time.perf_counter()
source = load(SOURCE)
cache = load(LOOKUP)
D = load(BASE)
A = cache["aux"]
reads = core.ReadIndex(A["reads"])
roster = {str(x) for x in A["roster"]}
single = set(tuple(x) for x in A["single"])
out, _ = core.correct(D, cache["geometry"], reads, roster, mode="both", single=single, carry_links=A["carry_links"])
blocked = kit_blocked(D, A_.kit_gate, A_.bands, A_.cluster_model, A_.kit_drawn)
cache["lost_names"] = lost.build_carries(out, D, source["geometry"], reads, roster, single=single, kit_blocked=blocked)
path = wg.out_path(f"{GAME}_v6_19c_lookup.pkl")
wg.dump_pickle(cache, path, protocol=pickle.HIGHEST_PROTOCOL)
L = cache["lost_names"]
report = dict(offline_s=round(time.perf_counter() - t0, 3), losses=L["losses"], carries=len(L["carries"]),
              carried_frames=sum(len(c["frames"]) for c in L["carries"]), rejected=L["rejected"],
              source_cache=SOURCE, v6_19_lookup=LOOKUP, base=BASE, lookup_bytes=os.path.getsize(path))
wg.dump_json(report, wg.out_path(f"{GAME}_lost_lookup.json"), indent=1)
print(json.dumps(report))
print("RUN", run)
