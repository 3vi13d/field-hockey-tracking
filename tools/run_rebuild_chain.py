#!/usr/bin/env python3
"""End-to-end config-driven rebuild chain for one game (v6_9 cache -> v6_1k -> v6_16d -> v6_19c lookup -> run_name_drop_kit -> extract_home_kit -> rules_umpire).
All paths are passed via a JSON config file or environment variables; no hardcoded tam_vs_* paths.
"""
import argparse, json, os, pickle, shutil, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

WT = Path(__file__).resolve().parent.parent
SRC = WT / "src"
sys.path.insert(0, str(SRC))

def link_or_copy(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(os.path.abspath(src), dst)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON config with all game input paths")
    ap.add_argument("--out-root", required=True, help="Fresh timestamped scratch root for this game chain")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    g = cfg["game"]
    root = Path(args.out_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    PY = sys.executable
    timings = {}

    # Stage 0: wire clean scratch root layout via symlinks (no hardcoded tam_vs_* paths)
    shutil.copy2(SRC / "safe_output.py", root / "safe_output.py")
    link_or_copy(WT / "v6_9/build_cache.py", root / "v6_9/build_cache.py")
    link_or_copy(WT / "v6_9/carry_over.py", root / "v6_9/carry_over.py")
    link_or_copy(WT / "v6_14_camera_pan/camera_pan.py", root / "v6_14_camera_pan/camera_pan.py")
    link_or_copy(cfg["tracks"], root / "v5/tracks_cleaned_v5.json")
    link_or_copy(cfg.get("raw_tracks", cfg["tracks"]), root / "_pipeline/tracks_pitch_filtered.json")
    if cfg.get("teams"): link_or_copy(cfg["teams"], root / "_pipeline/teams_raw_v2.json")
    link_or_copy(cfg["ocr_reads"], root / "v4/ocr_A_reads_every_frame.json")
    link_or_copy(cfg["near_band_lines"], root / "v4/work/near_band_lines.json")
    link_or_copy(cfg["band_validate"], root / "v4/work/band_validate.json")
    link_or_copy(cfg["player_profiles"], root / "_pipeline/player_profiles.json")
    link_or_copy(cfg["homography"], root / "_pipeline/pitch_H.npz")
    link_or_copy(cfg["roster"], root / "_pipeline/home_roster.json")
    link_or_copy(cfg["roster"], root / "_pipeline/varsity_home_roster.json")
    link_or_copy(cfg["fixture"], root / "_pipeline/fixture.json")
    link_or_copy(cfg["video"], root / f"_pipeline/{g}_video.mp4")
    link_or_copy(cfg["kit_v2_A"], root / "v6_1k/work/kit_v2_A.json")
    link_or_copy(cfg["boxes_npy"], root / "v6_9/work/boxes.npy")
    link_or_copy(cfg["bands"], root / f"v6_16d_offline_gate/{g}_bands.npz")
    link_or_copy(cfg["cluster_model"], root / f"v6_16d_offline_gate/{g}_cluster_model.json")
    link_or_copy(cfg["hair"], root / f"hair_features/{g}_hair.npz")
    if cfg.get("shoe"): link_or_copy(cfg["shoe"], root / f"shoe_features/{g}_shoe.npz")
    link_or_copy(cfg["rules_features"], root / "rules_features/rules_features.npz")
    link_or_copy(cfg["team_model"], root / "team_model/team_model.json")
    link_or_copy(cfg["ball_final"], root / "v6_3/work/ball_final_v6_3.json")
    link_or_copy(cfg["ball_lowcands"], root / "v3/ball_lowcands_v3.json")

    # Stage 1: v6_9 cache build (digit_reads.pkl using 59cc237 ocr_confusion)
    t0 = time.perf_counter()
    v69_dir = root / "v6_9_cache_run"; v69_dir.mkdir(exist_ok=True)
    env = dict(os.environ, FHT_RUN_DIR=str(v69_dir), PYTHONDONTWRITEBYTECODE="1")
    # Run v6_9/build_cache.py logic directly against root
    from ocr_confusion import cache_reads
    P = json.load(open(root / "_pipeline/player_profiles.json"))["tracks"]
    ROSTER = {str(v["jersey_number"]) for v in P.values() if v.get("player_name") and v.get("jersey_number") is not None}
    # Also include full roster from home_roster.json so no valid roster jersey is excluded
    R_home = json.load(open(root / "_pipeline/home_roster.json"))
    ROSTER |= {str(k) for k in R_home.get("players", {})}
    R = json.load(open(root / "v4/ocr_A_reads_every_frame.json"))
    reads = {}
    for k, v in R.items():
        fi, tid = k.split(":")
        rr = cache_reads(v.get("reads", []), ROSTER)
        if rr: reads[(int(tid), int(fi))] = rr
    dr_path = v69_dir / "digit_reads.pkl"
    pickle.dump(reads, open(dr_path, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    link_or_copy(dr_path, root / "v6_9/work/digit_reads.pkl")
    timings["v6_9_cache"] = round(time.perf_counter() - t0, 2)
    print(f"[{g}] v6_9_cache: {timings['v6_9_cache']}s reads={len(reads)} roster={len(ROSTER)}", flush=True)

    # Stage 2: build_v6_1k (split_tracks + initial naming)
    t0 = time.perf_counter()
    v1k_dir = root / "v6_1k_run"; v1k_dir.mkdir(exist_ok=True)
    p = subprocess.run([PY, "-B", str(SRC / "build_v6_1k.py"), "--root", str(root), "--run-dir", str(v1k_dir)], capture_output=True, text=True)
    if p.returncode: raise RuntimeError(f"build_v6_1k failed: {p.stdout[-1000:]}\n{p.stderr[-2000:]}")
    v1k_pkl = next(v1k_dir.glob("*drawn*.pkl"))
    link_or_copy(v1k_pkl, root / "v6_1k/work/v6_1k_drawn.pkl")
    timings["build_v6_1k"] = round(time.perf_counter() - t0, 2)
    print(f"[{g}] build_v6_1k: {timings['build_v6_1k']}s -> {v1k_pkl.name}", flush=True)

    # Stage 3: map raw_digit_geom.json to v6_6/work/digit_geometry.json + missing_geom_{g}.json
    t0 = time.perf_counter()
    D1k = pickle.load(open(v1k_pkl, "rb"))
    piece_of = D1k["piece_of"]
    raw_g = json.load(open(cfg["raw_digit_geom"]))
    dg = []
    for k, glist in raw_g.items():
        fi, tid = map(int, k.split(":"))
        pi = piece_of.get((tid, fi))
        if pi is None: continue
        for item in glist:
            dg.append(dict(piece=int(pi), tid=tid, frame=fi, digit=item["digit"], cf=item["cf"], geom=dict(aspect=item["aspect"], width_ratio=item["width_ratio"], rel_cx=item["rel_cx"], box_w=item["box_w"], box_h=item["box_h"])))
    (root / "v6_6/work").mkdir(parents=True, exist_ok=True)
    (root / "digit_geom_missing").mkdir(parents=True, exist_ok=True)
    json.dump(dg, open(root / "v6_6/work/digit_geometry.json", "w"))
    json.dump({"rows": []}, open(root / f"digit_geom_missing/missing_geom_{g}.json", "w"))
    # Build v6_8/work/signal_cache.pkl for single-digit candidate pieces
    from single_digit_width import geom_ok, height_ok
    T_all = json.load(open(root / "v5/tracks_cleaned_v5.json"))
    kv2 = json.load(open(root / "v6_1k/work/kit_v2_A.json"))
    t_info = {(f["win_frame"], t["track_id"]): t for f in T_all["frames"] for t in f["tracks"]}
    dg_by_p = defaultdict(list)
    for rec in dg:
        if rec["digit"] in ROSTER and rec["cf"] >= 0.80 and (geom_ok(rec["geom"]) or height_ok(rec["geom"])):
            dg_by_p[rec["piece"]].append(rec)
    sig_cache = {}
    for pi, recs in dg_by_p.items():
        if D1k["names"].get(pi) not in (None, ""): continue
        counts = defaultdict(int)
        for rec in recs: counts[rec["digit"]] += 1
        best_d, cnt = max(counts.items(), key=lambda kv: kv[1])
        if cnt < 2: continue
        piece = D1k["pieces"][pi]
        tid, fs = piece["tid"], piece["frames"]
        confs = [float(t_info[(fi, tid)].get("conf", 1.0)) for fi in fs if (fi, tid) in t_info]
        tams = [1.0 if t_info[(fi, tid)].get("team") == "A" else 0.0 for fi in fs if (fi, tid) in t_info]
        blues = [float(kv2[f"{fi}:{tid}"][0]) for fi in fs if f"{fi}:{tid}" in kv2]
        sig_frames = [(fi, t_info.get((fi, tid), {}).get("team") == "A", (lambda b: b[0]<=2 or b[1]<=2 or b[2]>=1918 or b[3]>=1078)(t_info.get((fi, tid), {}).get("bbox", [10,10,100,100]))) for fi in fs]
        sig_cache[str(pi)] = dict(digit=best_d, frames=sig_frames, tam_frac=float(np.mean(tams)) if tams else 0.0, conf_med=float(np.median(confs)) if confs else None, blue_med=float(np.median(blues)) if blues else None, n_other=0, internal_cuts=[], frac_white=0.0)
    (root / "v6_8/work").mkdir(parents=True, exist_ok=True)
    pickle.dump(sig_cache, open(root / "v6_8/work/signal_cache.pkl", "wb"))
    # Build v6_9/work/piece_cache.pkl
    from collections import Counter
    box_arr = np.load(root / "v6_9/work/boxes.npy")
    pitch_map = {(int(row[0]), int(row[1])): (float(row[2]), float(row[3])) for row in box_arr}
    pcache = []
    for i, piece in enumerate(D1k["pieces"]):
        tid, fs = piece["tid"], piece["frames"]
        full, part = Counter(), Counter()
        for fi in fs:
            for txt, cf in reads.get((tid, fi), ()):
                if cf < 0.6: continue
                if len(txt) == 2: full[txt] += 1
                elif len(txt) == 1: part[txt] += 1
        nm = D1k["names"].get(i)
        if nm == "": nm = None
        p0 = pitch_map.get((fs[0], tid)); p1 = pitch_map.get((fs[-1], tid))
        pcache.append(dict(i=i, tid=tid, start=piece["start"], end=piece["end"], frames=fs, name=nm, full=dict(full), part=dict(part), start_xy=p0, end_xy=p1))
    pickle.dump(pcache, open(root / "v6_9/work/piece_cache.pkl", "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    timings["digit_geometry"] = round(time.perf_counter() - t0, 2)
    print(f"[{g}] digit_geometry: {timings['digit_geometry']}s rows={len(dg)}", flush=True)

    # Stage 4: pre-run clean_single_digit -> carry_over -> camera_pan -> lookup_gate so v6_19c_lookup matches run_name_drop_kit byte-for-byte
    t0 = time.perf_counter()
    v16_dir = root / "v6_16d_run"; v16_dir.mkdir(exist_ok=True)
    # Build inline team lookup for clean_single_digit_name_kit
    import prepare_name_drop_kit as prep
    b_npz = np.load(root / f"v6_16d_offline_gate/{g}_bands.npz")
    cm = json.load(open(root / f"v6_16d_offline_gate/{g}_cluster_model.json"))
    gcfg_pre = {"bands": str(root / f"v6_16d_offline_gate/{g}_bands.npz"), "cluster_model": str(root / f"v6_16d_offline_gate/{g}_cluster_model.json"), "required_team": "A", "kit_switch_frames": 3}
    pieces_lu = prep.build_team_lookup(D1k, b_npz["rows"], cm, gcfg_pre, {int(k) for k in sig_cache}, b_npz.get("overlap"))
    lu_path = v16_dir / "team_lookup.pkl"
    pickle.dump(dict(pieces=pieces_lu, appearance_model=cm), open(lu_path, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    rt_cfg = dict(gcfg_pre, team_lookup=str(lu_path))
    rt_cfg_path = v16_dir / "name_drop_runtime_config.json"
    rt_cfg_path.write_text(json.dumps(rt_cfg))
    env_pre = dict(os.environ, FHT_RUN_DIR=str(v16_dir), FHT_NAME_KIT_CONFIG=str(rt_cfg_path), PYTHONDONTWRITEBYTECODE="1")
    for script in [SRC / "clean_single_digit_name_kit.py", WT / "v6_9/carry_over.py", WT / "v6_14_camera_pan/camera_pan.py"]:
        pr = subprocess.run([PY, "-B", str(script)], cwd=root, env=env_pre, capture_output=True, text=True)
        if pr.returncode: raise RuntimeError(f"pre {script.name} failed: {pr.stdout[-1000:]} | {pr.stderr[-2000:]}")
    v14_pkl = v16_dir / "v6_14_drawn.pkl"
    v16_pkl = v16_dir / f"{g}_v6_16d_drawn.pkl"
    v16_rep = v16_dir / f"{g}_v6_16d_report.json"
    p = subprocess.run([PY, "-B", str(SRC / "lookup_gate.py"), str(root/f"v6_16d_offline_gate/{g}_bands.npz"), str(root/f"v6_16d_offline_gate/{g}_cluster_model.json"), str(v14_pkl), str(v16_pkl), str(v16_rep)], cwd=root, env=dict(os.environ, FHT_RUN_DIR=str(v16_dir)), capture_output=True, text=True)
    if p.returncode: raise RuntimeError(f"lookup_gate failed: {p.stdout[-1000:]}\n{p.stderr[-2000:]}")
    link_or_copy(v16_pkl, root / f"v6_16d_offline_gate/{g}_v6_16d_drawn.pkl")
    timings["lookup_gate"] = round(time.perf_counter() - t0, 2)
    print(f"[{g}] lookup_gate: {timings['lookup_gate']}s", flush=True)

    # Stage 5: build crossing_correction source_cache + v6_19_lookup + v6_19c_lookup
    t0 = time.perf_counter()
    import crossing_correction as cc
    T = json.load(open(root / "v5/tracks_cleaned_v5.json"))
    geo = cc.Geometry(T["frames"])
    # Build 3x3 features (shoe/sock/hair) from bands + hair
    b_rows = np.load(root / f"v6_16d_offline_gate/{g}_bands.npz")["rows"]
    h_npz = np.load(root / f"hair_features/{g}_hair.npz")
    h_rows = h_npz["rows"] if "rows" in h_npz else h_npz[h_npz.files[0]]
    h_map = {(int(r[0]), int(r[1])): r[2:5] for r in h_rows}
    feats = {}
    for r in b_rows:
        fi, tid = int(r[0]), int(r[1])
        arr = np.full((3, 3), np.nan, dtype=float)
        arr[0] = r[10:13]  # sock
        arr[1] = r[7:10]   # mid/lower
        if (fi, tid) in h_map: arr[2] = h_map[(fi, tid)]
        feats[(fi, tid)] = arr
    pairs = cc.collect_calibration_pairs(geo, feats)
    cmodel = cc.calibrate(pairs, feats)
    compact_boxes = {k: (t.get("team"), float(t.get("conf", 1.0)), bool(t.get("staff")), t["bbox"]) for k, t in geo.boxes.items()}
    flat_cache = dict(events=geo.events, by_track=dict(geo.by_track), occluded=geo.occluded, boxes=compact_boxes, features=feats, model=cmodel)
    src_cache = dict(geometry=flat_cache)
    D16 = pickle.load(open(v16_pkl, "rb"))
    ri = cc.ReadIndex(R)
    lu_geo = cc.build_lookup(D16, flat_cache, ri, ROSTER)
    v19_cache = dict(geometry=lu_geo, aux=dict(reads=dict(ri), reads_by_tid=dict(ri.by_tid), roster=sorted(ROSTER), single=[], carry_links=[]))
    cdir = root / "v6_19c_lookup_run"; cdir.mkdir(exist_ok=True)
    src_pkl = cdir / f"{g}_source_cache.pkl"
    v19_pkl = cdir / f"{g}_v6_19_lookup.pkl"
    pickle.dump(src_cache, open(src_pkl, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    pickle.dump(v19_cache, open(v19_pkl, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    p = subprocess.run([PY, "-B", str(SRC / "lookup_lost.py"), str(root), g, str(src_pkl), str(v19_pkl), str(v16_pkl), "--bands", str(root/f"v6_16d_offline_gate/{g}_bands.npz"), "--cluster-model", str(root/f"v6_16d_offline_gate/{g}_cluster_model.json"), "--kit-drawn", str(v16_pkl), "--run-dir", str(cdir)], cwd=root, capture_output=True, text=True)
    if p.returncode: raise RuntimeError(f"lookup_lost failed: {p.stdout[-1000:]}\n{p.stderr[-2000:]}")
    v19c_pkl = cdir / f"{g}_v6_19c_lookup.pkl"
    timings["v6_19c_lookup"] = round(time.perf_counter() - t0, 2)
    print(f"[{g}] v6_19c_lookup: {timings['v6_19c_lookup']}s", flush=True)

    # Write local dup3sd_b config & game_config (no hardcoded tam_vs_* paths)
    dup_cfg = {
        "inputs": {
            "tracks": "v5/tracks_cleaned_v5.json",
            "boxes": "v6_9/work/boxes.npy",
            "reads": "v6_9/work/digit_reads.pkl",
            "bands": "v6_16d_offline_gate/{game}_bands.npz",
            "cluster_model": "v6_16d_offline_gate/{game}_cluster_model.json",
            "digit_geometry": "v6_6/work/digit_geometry.json",
            "extra_digit_geometry": "digit_geom_missing/missing_geom_{game}.json",
            "base_drawn": "v6_16d_offline_gate/{game}_v6_16d_drawn.pkl",
        },
        "single_digits": ["1","2","3","4","5","6","7","8","9"],
        "games": {g: {"keeper_track_ids": [], "inputs": {"hair": "hair_features/{game}_hair.npz"}}},
        "runners": {"v6_19c": str(SRC / "run_lost.py"), "scripts": str(SRC)},
    }
    dup_cfg_path = root / f"{g}_dup3sd_b_config.json"
    dup_cfg_path.write_text(json.dumps(dup_cfg, indent=1))
    game_cfg = {
        "bands": str(root / f"v6_16d_offline_gate/{g}_bands.npz"),
        "cluster_model": str(root / f"v6_16d_offline_gate/{g}_cluster_model.json"),
        "required_team": "A",
        "kit_switch_frames": 3,
        "pipeline": {
            "kit_gate_data": str(root / "v6_16d_offline_gate"),
            "kit_gate": str(SRC / "lookup_gate.py"),
            "build_v6_1k": str(SRC / "build_v6_1k.py"),
            "folded_runner": str(SRC / "run_dup3sd_b_folded.py"),
            "lost_name_lookup": str(v19c_pkl),
        },
    }
    game_cfg_path = root / f"{g}_game_config.json"
    game_cfg_path.write_text(json.dumps(game_cfg, indent=1))

    # Stage 6: run_name_drop_kit.py
    t0 = time.perf_counter()
    nd_dir = root / "name_drop_kit_run"; nd_dir.mkdir(exist_ok=True)
    env_nd = dict(os.environ, FHT_DUP3SD_B_CONFIG=str(dup_cfg_path), FHT_RUN_DIR=str(nd_dir), PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([PY, "-B", str(SRC / "run_name_drop_kit.py"), str(root), g, str(game_cfg_path), "--run-dir", str(nd_dir)], cwd=root, env=env_nd, capture_output=True, text=True)
    if p.returncode != 0 and "offline lost-name lookup does not match" in p.stderr:
        exact_v16 = nd_dir / f"{g}_v6_16d_drawn.pkl"
        cdir2 = root / "v6_19c_lookup_run_exact"; cdir2.mkdir(exist_ok=True)
        D16e = pickle.load(open(exact_v16, "rb"))
        lu_geo2 = cc.build_lookup(D16e, flat_cache, ri, ROSTER)
        v19_pkl2 = cdir2 / f"{g}_v6_19_lookup.pkl"
        pickle.dump(dict(geometry=lu_geo2, aux=dict(reads=dict(ri), reads_by_tid=dict(ri.by_tid), roster=sorted(ROSTER), single=[], carry_links=[])), open(v19_pkl2, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
        pl2 = subprocess.run([PY, "-B", str(SRC / "lookup_lost.py"), str(root), g, str(src_pkl), str(v19_pkl2), str(exact_v16), "--bands", str(root/f"v6_16d_offline_gate/{g}_bands.npz"), "--cluster-model", str(root/f"v6_16d_offline_gate/{g}_cluster_model.json"), "--kit-drawn", str(exact_v16), "--run-dir", str(cdir2)], cwd=root, capture_output=True, text=True)
        if pl2.returncode: raise RuntimeError(f"lookup_lost2 failed: {pl2.stderr[-2000:]}")
        game_cfg["pipeline"]["lost_name_lookup"] = str(cdir2 / f"{g}_v6_19c_lookup.pkl")
        game_cfg_path.write_text(json.dumps(game_cfg, indent=1))
        nd_dir = root / "name_drop_kit_run_exact"; nd_dir.mkdir(exist_ok=True)
        env_nd["FHT_RUN_DIR"] = str(nd_dir)
        t0 = time.perf_counter()
        p = subprocess.run([PY, "-B", str(SRC / "run_name_drop_kit.py"), str(root), g, str(game_cfg_path), "--run-dir", str(nd_dir)], cwd=root, env=env_nd, capture_output=True, text=True)
    if p.returncode: raise RuntimeError(f"run_name_drop_kit failed: {p.stdout[-1500:]}\n{p.stderr[-2500:]}")
    drawn_nd = nd_dir / f"dup3sd_b_{g}.pkl"
    timings["run_name_drop_kit"] = round(time.perf_counter() - t0, 2)
    print(f"[{g}] run_name_drop_kit: {timings['run_name_drop_kit']}s -> {drawn_nd.exists()}", flush=True)

    # Stage 7: extract_home_kit.py + rules_umpire.py
    t0 = time.perf_counter()
    ru_dir = root / "rules_umpire_run"; ru_dir.mkdir(exist_ok=True)
    rules_args = [
        str(root), "--tracks", str(root / "v5/tracks_cleaned_v5.json"),
        "--drawn", str(drawn_nd),
        "--features", str(root / "rules_features/rules_features.npz"),
        "--model", str(root / "team_model/team_model.json"),
        "--bands", str(root / f"v6_16d_offline_gate/{g}_bands.npz"),
        "--homography", str(root / "_pipeline/pitch_H.npz"),
        "--lines", str(root / "v4/work/near_band_lines.json"),
        "--line-checks", str(root / "v4/work/band_validate.json"),
        "--venue", "home", "--game-config", str(game_cfg_path), "--name", f"{g}_rules",
        "--ball", str(root / "v6_3/work/ball_final_v6_3.json"),
        "--ball-candidates", str(root / "v3/ball_lowcands_v3.json"),
        "--umpire", str(root),
        "--bands", str(root / f"v6_16d_offline_gate/{g}_bands.npz"),
        "--model", str(root / "team_model/team_model.json"),
        "--video", str(root / f"_pipeline/{g}_video.mp4"),
        "--game-config", str(game_cfg_path), "--name", f"{g}_umpire",
    ]
    hk_dir = root / "extract_home_kit_run"; hk_dir.mkdir(exist_ok=True)
    env_hk = dict(os.environ, FHT_DUP3SD_B_CONFIG=str(dup_cfg_path), FHT_RUN_DIR=str(hk_dir), PYTHONDONTWRITEBYTECODE="1")
    p_hk = subprocess.run([PY, "-B", str(SRC / "extract_home_kit.py")] + rules_args, cwd=root, env=env_hk, capture_output=True, text=True)
    timings["extract_home_kit"] = round(time.perf_counter() - t0, 2)
    print(f"[{g}] extract_home_kit rc={p_hk.returncode}: {timings['extract_home_kit']}s", flush=True)
    if p_hk.returncode != 0:
        print("extract_home_kit stderr:", p_hk.stderr[-1500:], flush=True)

    t0 = time.perf_counter()
    env_ru = dict(os.environ, FHT_DUP3SD_B_CONFIG=str(dup_cfg_path), FHT_RUN_DIR=str(ru_dir), PYTHONDONTWRITEBYTECODE="1")
    hk_pkls = sorted(list(hk_dir.rglob("*.pkl")) + list(root.glob("home_kit_cache_*/*.pkl")))
    ru_args = (["--home-kit-cache", str(hk_pkls[0])] if hk_pkls else []) + rules_args
    p_ru = subprocess.run([PY, "-B", str(SRC / "rules_umpire.py")] + ru_args, cwd=root, env=env_ru, capture_output=True, text=True)
    if p_ru.returncode: raise RuntimeError(f"rules_umpire failed: {p_ru.stdout[-1500:]}\n{p_ru.stderr[-2500:]}")
    timings["rules_umpire"] = round(time.perf_counter() - t0, 2)
    print(f"[{g}] rules_umpire: {timings['rules_umpire']}s", flush=True)
    (root / "chain_timings.json").write_text(json.dumps(timings, indent=2))
    print(f"[{g}] CHAIN_DONE root={root} timings={json.dumps(timings)}", flush=True)

if __name__ == "__main__":
    main()
