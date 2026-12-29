"""Offline preparation for the isolated name-drop kit check.
Usage: prepare_name_drop_kit.py ROOT GAME_CONFIG
Game config supplies bands, learned cluster model, required team and kit_switch_frames.
"""
import json, os, pickle, runpy, sys, time
from collections import defaultdict
import numpy as np

def main():
    root = os.path.abspath(sys.argv[1])
    source_config = os.path.abspath(sys.argv[2])
    os.chdir(root)
    sys.path[:0] = [root, os.path.dirname(os.path.abspath(__file__))]
    import safe_output as wg
    from team_gate import nanmed, _labels_for

    start = time.perf_counter()
    with open(source_config) as f:
        config = json.load(f)
    run = wg.new_run_dir(root, "name_drop_kit_prep")
    wg.set_run_dir(run)
    resolve = lambda p: p if os.path.isabs(p) else os.path.join(root, p)
    with open(resolve(config["cluster_model"])) as f:
        model = json.load(f)
    rows = np.load(resolve(config["bands"]))["rows"]
    with open(resolve("v6_1k/work/v6_1k_drawn.pkl"), "rb") as f:
        D = pickle.load(f)
    piece_rows = defaultdict(list)
    for i in range(len(rows)):
        p = D["piece_of"].get((int(rows[i, 1]), int(rows[i, 0])))
        if p is not None:
            piece_rows[p].append(i)
    pids = list(piece_rows)
    shirt = np.array([nanmed(rows[piece_rows[p], 4:7]) for p in pids], float).reshape(-1, 3)
    sock = np.array([nanmed(rows[piece_rows[p], 10:13]) for p in pids], float).reshape(-1, 3)
    ls = _labels_for(shirt, model["shirt"])
    lk = _labels_for(sock, model["sock"])
    pieces = {}
    for k, p in enumerate(pids):
        piece = D["pieces"][p]
        pieces[str(p)] = dict(tid=piece["tid"], start=piece["start"], end=piece["end"],
                              shirt=ls[k], sock=lk[k])
    n = config.get("kit_switch_frames")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("kit_switch_frames must be a positive integer in the game config")
    selected = [i for p in pids for i in piece_rows[p] if not rows[i, 3]]
    frame_shirt = _labels_for(rows[selected, 4:7].reshape(-1, 3), model["shirt"])
    frame_sock = _labels_for(rows[selected, 10:13].reshape(-1, 3), model["sock"])
    frame_labels = {}
    for j, i in enumerate(selected):
        p = D["piece_of"][int(rows[i, 1]), int(rows[i, 0])]
        frame_labels.setdefault(str(p), []).append(
            [int(rows[i, 0]), frame_shirt[j], frame_sock[j]])
    for p in pids:
        pieces[str(p)]["frame_kit"] = sorted(frame_labels.get(str(p), []), key=lambda o: o[0])
    lookup = dict(source=dict(bands=resolve(config["bands"]), model=resolve(config["cluster_model"])),
                  pieces=pieces)
    wg.dump_json(lookup, os.path.join(run, "team_lookup.json"))
    runtime = dict(config, team_lookup="team_lookup.json", piece_cache=os.path.join(run, "piece_cache.pkl"))
    cfg = os.path.join(run, "game_config.json")
    wg.dump_json(runtime, cfg, indent=1)

    os.environ["FHT_NAME_KIT_CONFIG"] = cfg
    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "clean_single_digit_name_kit.py")
    sys.argv = [script]
    runpy.run_path(script, run_name="__main__")
    script = os.path.join(root, "v6_9", "build_piece_cache.py")
    sys.argv = [script]
    runpy.run_path(script, run_name="__main__")
    print(json.dumps(dict(preparation=run, config=cfg, offline_seconds=round(time.perf_counter() - start, 3))))

if __name__ == "__main__":
    main()
