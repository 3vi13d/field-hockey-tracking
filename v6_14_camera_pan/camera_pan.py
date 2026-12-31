"""Chain wrapper for v6_14_camera_pan/camera_pan.py delegating to src/camera_pan.py."""
import json, os, pickle, sys
sys.path.insert(0, os.getcwd()); import safe_output as wg; wg.set_run_dir(os.environ['FHT_RUN_DIR'])
SRC = os.path.abspath(os.path.join(os.path.realpath(__file__), "..", "..", "src"))
if SRC not in sys.path: sys.path.insert(0, SRC)
from camera_pan import apply_camera_pan
D = pickle.load(open(wg.out_path("v6_9_drawn.pkl"), "rb"))
tracks = json.load(open(wg.in_path("v5/tracks_cleaned_v5.json")))
res = apply_camera_pan(D, tracks, team="A")
wg.dump_pickle(res, wg.out_path("v6_14_drawn.pkl"), protocol=pickle.HIGHEST_PROTOCOL)
