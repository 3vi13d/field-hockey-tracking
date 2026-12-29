"""Run v6.19 and carry lost names using offline results.
Usage: run_lost.py ROOT GAME CACHE DRAWN_IN [--run-dir DIR]"""
import os, sys, json, pickle, time, gc
ROOT = os.path.abspath(sys.argv[1])
GAME, CACHE, DRAWN = sys.argv[2:5]
sys.path.insert(0, ROOT)
import safe_output as wg
wg.begin_run(ROOT, "v6_19c")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crossing_correction as core
import lost_name_carry as lost

t0 = time.perf_counter()
gc_was_on = gc.isenabled()
gc.disable()
try:
    with open(CACHE, "rb") as f:
        cache = pickle.load(f)
    with open(DRAWN, "rb") as f:
        D = pickle.load(f)
    A = cache["aux"]
    reads = core.ReadIndex.__new__(core.ReadIndex)
    dict.__init__(reads, A["reads"])
    reads.by_tid = core.defaultdict(list, A["reads_by_tid"])
    reads.memo = {}
    out, report = core.correct(D, cache["geometry"], reads, set(A["roster"]), mode="both",
                               single=set(tuple(x) for x in A["single"]), carry_links=A["carry_links"])
    out, carried = lost.apply_carries(out, cache["lost_names"])
    report["lost_names"] = carried
    report["seconds"] = round(time.perf_counter() - t0, 3)
    wg.dump_pickle(out, wg.out_path(f"{GAME}_v6_19c_drawn.pkl"), protocol=pickle.HIGHEST_PROTOCOL)
finally:
    if gc_was_on:
        gc.enable()
report["base_input"] = DRAWN
wg.dump_json(report, wg.out_path(f"{GAME}_v6_19c_report.json"), indent=1)
print(json.dumps({k: v for k, v in carried.items() if k != "carried"} | {"run": wg.run_dir()}))
