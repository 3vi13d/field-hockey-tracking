"""Chain wrapper for v6_9/carry_over.py delegating to src/carry_over.py."""
import json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.getcwd()); import safe_output as wg; wg.set_run_dir(os.environ['FHT_RUN_DIR'])
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(os.path.realpath(__file__), "..", "..", "src"))
sys.path = [SRC] + [x for x in sys.path if os.path.abspath(x or ".") != HERE]
from carry_over import apply_carry_over
from split_tracks import parse_reads
pcache = pickle.load(open('v6_9/work/piece_cache.pkl', 'rb'))
D = pickle.load(open(wg.out_path("v6_8_drawn.pkl"), "rb"))
tracks = json.load(open(wg.in_path("v5/tracks_cleaned_v5.json")))
reads = parse_reads(json.load(open(wg.in_path("v4/ocr_A_reads_every_frame.json"))))
roster = json.load(open("_pipeline/home_roster.json")) if os.path.isfile("_pipeline/home_roster.json") else None
pitch_at = None
if os.path.isfile("v6_9/work/boxes.npy"):
    arr = np.load("v6_9/work/boxes.npy")
    pitch_at = {(int(r[0]), int(r[1])): (float(r[2]), float(r[3])) for r in arr}
res = apply_carry_over(D, tracks, reads, roster=roster, team="A", pitch_at=pitch_at)
wg.dump_pickle(res, wg.out_path("v6_9_drawn.pkl"), protocol=pickle.HIGHEST_PROTOCOL)
