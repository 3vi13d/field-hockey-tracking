"""Build the team lookup for the isolated name-drop kit check.
Usage: prepare_name_drop_kit.py ROOT GAME_CONFIG
The runner can also build this lookup in memory without a separate preparation run.
Game config supplies bands, learned cluster model, required team and kit_switch_frames.
"""
import json, os, pickle, runpy, sys, time
from collections import defaultdict

SHARED = {}


def build_team_lookup(D, rows, model, config, relevant=None, overlap=None):
    import numpy as np
    from team_gate import nanmed, _labels_for

    n = config.get("kit_switch_frames")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("kit_switch_frames must be a positive integer in the game config")
    piece_rows = defaultdict(list)
    piece_of = D["piece_of"]
    keys = zip(rows[:, 1].astype(int).tolist(), rows[:, 0].astype(int).tolist())
    for i, key in enumerate(keys):
        p = piece_of.get(key)
        if p is not None and (relevant is None or p in relevant):
            piece_rows[p].append(i)
    pids = list(piece_rows)
    shirt = np.array([nanmed(rows[piece_rows[p], 4:7]) for p in pids], float).reshape(-1, 3)
    sock = np.array([nanmed(rows[piece_rows[p], 10:13]) for p in pids], float).reshape(-1, 3)
    ls = _labels_for(shirt, model["shirt"])
    lk = _labels_for(sock, model["sock"])
    pieces = {}
    selected = []
    owner = []
    for k, p in enumerate(pids):
        piece = D["pieces"][p]
        pieces[str(p)] = dict(tid=piece["tid"], start=piece["start"], end=piece["end"],
                              shirt=ls[k], sock=lk[k], frame_kit=[])
        if ls[k] == "A" and lk[k] == "A":
            for i in piece_rows[p]:
                if not rows[i, 3]:
                    selected.append(i)
                    owner.append(str(p))
    selected_rows = rows[selected] if selected else rows[:0]
    bands = selected_rows[:, 4:13]
    frame_shirt = _labels_for(bands[:, 0:3].reshape(-1, 3), model["shirt"])
    frame_sock = _labels_for(bands[:, 6:9].reshape(-1, 3), model["sock"])
    colours = bands.tolist()
    frames = selected_rows[:, 0].astype(int).tolist()
    for j, p in enumerate(owner):
        pieces[p]["frame_kit"].append([frames[j], frame_shirt[j], frame_sock[j], colours[j]])
    for entry in pieces.values():
        entry["frame_kit"].sort(key=lambda o: o[0])
    if overlap is not None:
        named = {int(p) for p in owner}
        hits = defaultdict(list)
        for fi, tid in np.asarray(overlap).reshape(-1, 2).tolist():
            p = piece_of.get((tid, fi))
            if p in named:
                hits[p].append(fi)
        for p in named:
            pieces[str(p)]["overlap"] = sorted(hits[p])
    return pieces


def load_lookup(path):
    if SHARED.get("lookup_path") == os.path.abspath(path):
        return SHARED["lookup"]
    if path.endswith(".pkl"):
        with open(path, "rb") as f:
            return pickle.load(f)
    with open(path) as f:
        return json.load(f)


def main():
    import numpy as np
    root = os.path.abspath(sys.argv[1])
    source_config = os.path.abspath(sys.argv[2])
    os.chdir(root)
    sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), root]
    import safe_output as wg

    start = time.perf_counter()
    with open(source_config) as f:
        config = json.load(f)
    run = wg.new_run_dir(root, "name_drop_kit_prep")
    wg.set_run_dir(run)
    resolve = lambda p: p if os.path.isabs(p) else os.path.join(root, p)
    with open(resolve(config["cluster_model"])) as f:
        model = json.load(f)
    with np.load(resolve(config["bands"])) as z:
        rows = z["rows"]
        overlap = z["overlap"] if "overlap" in z.files else None
    with open(resolve("v6_1k/work/v6_1k_drawn.pkl"), "rb") as f:
        D = pickle.load(f)
    pieces = build_team_lookup(D, rows, model, config, overlap=overlap)
    lookup = dict(source=dict(bands=resolve(config["bands"]), model=resolve(config["cluster_model"])),
                  pieces=pieces, appearance_model=model)
    wg.dump_pickle(lookup, os.path.join(run, "team_lookup.pkl"), protocol=pickle.HIGHEST_PROTOCOL)
    runtime = dict(config, team_lookup="team_lookup.pkl", piece_cache=os.path.join(run, "piece_cache.pkl"))
    cfg = os.path.join(run, "game_config.json")
    wg.dump_json(runtime, cfg, indent=1)

    os.environ["FHT_NAME_KIT_CONFIG"] = cfg
    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "clean_single_digit_name_kit.py")
    sys.argv = [script]
    runpy.run_path(script, run_name="__main__")
    script = resolve((config.get("pipeline") or {}).get("build_piece_cache", "v6_9/build_piece_cache.py"))
    sys.argv = [script]
    runpy.run_path(script, run_name="__main__")
    print(json.dumps(dict(preparation=run, config=cfg, offline_seconds=round(time.perf_counter() - start, 3))))

if __name__ == "__main__":
    main()
