#!/usr/bin/env python3
"""Run all post-stitch rebuild stages (bands, cluster_model, kit_v2_A, boxes_5col,
hair, shoe, rules_features, team_model, player_profiles, incremental OCR, full chain,
and canonical render) for DN and MC into fresh timestamped _scratch_runs folders."""
import json, os, shutil, subprocess, sys, time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

WT = Path.home() / "fieldhockey/AI/_leon_rebuild_20261231/wt"
S = Path.home() / "fieldhockey/AI/_scratch_runs"
DATA = Path.home() / "fieldhockey/field-hockey-data"
PY = str(Path.home() / "fieldhockey/AI/_venv_fh/bin/python")

sys.path.insert(0, str(WT / "src"))
import adaptive_kit_v3 as ak
import rules_features as rf
import clean_single_digit_name_kit as csdnk

def ts():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def run_cmd(cmd, cwd=None, env=None, label=""):
    t0 = time.perf_counter()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] START {label}", flush=True)
    e = dict(os.environ)
    e["PYTHONPATH"] = f"{WT}/src" + (":" + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    if env:
        e.update(env)
    r = subprocess.run(cmd, cwd=cwd, env=e)
    dt = time.perf_counter() - t0
    print(f"[{datetime.now().strftime('%H:%M:%S')}] DONE  {label} rc={r.returncode} ({dt:.1f}s)", flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"{label} failed with rc={r.returncode}")

def build_boxes_5col(tracks_path, homography_path, out_path):
    T = json.load(open(tracks_path))
    H_data = np.load(homography_path)
    Hs = H_data["H_img_to_pitch_yd"]
    valid = H_data["valid_mask"] if "valid_mask" in H_data else np.ones(len(Hs), dtype=bool)
    rows = []
    for f in T["frames"]:
        fi = f["win_frame"]
        v = bool(valid[fi]) if fi < len(valid) else False
        H = Hs[fi] if fi < len(Hs) else None
        for t in f["tracks"]:
            x1, y1, x2, y2 = t["bbox"]
            fx, fy = 0.5 * (x1 + x2), y2
            if v and H is not None and np.isfinite(H).all():
                p = H @ np.array([fx, fy, 1.0], float)
                px, py = (p[0] / p[2], p[1] / p[2]) if abs(p[2]) > 1e-9 else (np.nan, np.nan)
                ok = 1.0 if (np.isfinite(px) and np.isfinite(py)) else 0.0
            else:
                px, py, ok = np.nan, np.nan, 0.0
            rows.append([fi, t["track_id"], px, py, ok])
    arr = np.array(rows, np.float32).reshape(-1, 5)
    np.save(out_path, arr)
    print(f"  boxes_5col: {arr.shape} -> {out_path}", flush=True)

def build_shoe_npz(video_path, tracks_path, out_path):
    T = json.load(open(tracks_path))
    by_f = {f["win_frame"]: [t for t in f["tracks"] if t.get("team") == "A" and not t.get("staff") and t.get("conf", 1) >= 0.30] for f in T["frames"]}
    cap = cv2.VideoCapture(video_path)
    rows = []
    fi = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        ts_list = by_f.get(fi)
        if ts_list:
            H, W = img.shape[:2]
            for t in ts_list:
                x1, y1, x2, y2 = [int(round(v)) for v in t["bbox"]]
                h, w = y2 - y1, x2 - x1
                if h < 20 or w < 6:
                    continue
                ya = max(0, y1 + int(0.85 * h)); yb = min(H, y2)
                xa = max(0, x1 + int(0.15 * w)); xb = min(W, x2 - int(0.15 * w))
                crop = img[ya:yb, xa:xb]
                if crop.size == 0:
                    continue
                lab = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab)
                l_med = float(np.median(lab[:, :, 0]))
                rows.append([fi, t["track_id"], l_med])
        fi += 1
    cap.release()
    arr = np.array(rows, np.float32).reshape(-1, 3)
    np.savez_compressed(out_path, rows=arr)
    print(f"  shoe_npz: {arr.shape} -> {out_path}", flush=True)

def build_cluster_and_kit_v2(bands_npz, tracks_path, out_cluster, out_kit_v2):
    d = np.load(bands_npz)
    rows = d["rows"]
    T = json.load(open(tracks_path))
    team_map = {(f["win_frame"], t["track_id"]): t.get("team") for f in T["frames"] for t in f["tracks"]}
    a_shirt, b_shirt, a_sock, b_sock = [], [], [], []
    kit_v2 = {}
    for r in rows:
        fi, tid = int(r[0]), int(r[1])
        tm = team_map.get((fi, tid))
        sh = r[4:7]; sk = r[10:13]
        if tm == "A":
            if np.isfinite(sh).all():
                a_shirt.append(sh)
                kit_v2[f"{fi}:{tid}"] = [round(float(sh[0]) / 255.0, 4)]
            if np.isfinite(sk).all():
                a_sock.append(sk)
        elif tm == "B":
            if np.isfinite(sh).all(): b_shirt.append(sh)
            if np.isfinite(sk).all(): b_sock.append(sk)
    def fit_part(A, B):
        A = np.array(A, float); B = np.array(B, float)
        X = np.vstack([B, A])
        mu = np.mean(X, axis=0)
        sd = np.maximum(np.std(X, axis=0), 1e-6)
        cB = ((np.mean(B, axis=0) - mu) / sd).tolist()
        cA = ((np.mean(A, axis=0) - mu) / sd).tolist()
        return {"mu": mu.tolist(), "sd": sd.tolist(), "centres": [cB, cA], "team": ["B", "A"]}
    cm = {"shirt": fit_part(a_shirt, b_shirt), "sock": fit_part(a_sock, b_sock)}
    json.dump(cm, open(out_cluster, "w"), indent=2)
    json.dump(kit_v2, open(out_kit_v2, "w"))
    print(f"  cluster_model & kit_v2_A ({len(kit_v2)} keys)", flush=True)

def run_game(g):
    stamp = ts()
    if g == "dn":
        video = "/Users/edcortis/fieldhockey/AI/Tam vs DelNorte Q2.mp4"
        stitched = S / "dn_stitch_v2_20261231_114946/tracks_stitched.json"
        raw_tracks = S / "dn_test_ak_pre_cf96756_20261231_114359/tracks_teams.json"
        raw_teams = S / "dn_test_ak_pre_cf96756_20261231_114359/teams.json"
        prev_tracks = S / "dn_stitch_tracks_20261231_093807/tracks_stitched.json"
        prev_reads = S / "dn_ocr_reads_20261231_102146/ocr_A_reads_every_frame.json"
        prev_geom = S / "dn_ocr_reads_20261231_102146/raw_digit_geom.json"
        homography = S / "homography_20261231/dn_pitch_H.npz"
        near_lines = S / "pitch_lines_20261231/dn_near_band_lines.json"
        band_val = S / "pitch_lines_20261231/dn_band_validate.json"
        fixture = DATA / "fixtures/fixture_dn.json"
        ball_final = S / "dn_ball_roi_20261231_100254/ball_final.json"
        ball_lowcands = S / "dn_ball_physics_20261231_095101/ball_lowcands.json"
        title = "Tam vs Del Norte Q2 (rebuild v2 59cc237)"
        mp4_name = "tam_vs_delnorte_q2_rebuild_v2.mp4"
    else:
        video = str(S / "mc_video_30fps_20261231_092525/tam_vs_mc_q1_30fps.mp4")
        stitched = S / "mc_stitch_v2_20261231_114946/tracks_stitched.json"
        raw_tracks = S / "mc_test_ak_pre_cf96756_20261231_114556/tracks_teams.json"
        raw_teams = S / "mc_test_ak_pre_cf96756_20261231_114556/teams.json"
        prev_tracks = S / "mc_stitch_tracks_20261231_093807/tracks_stitched.json"
        prev_reads = S / "mc_ocr_reads_20261231_104707/ocr_A_reads_every_frame.json"
        prev_geom = S / "mc_ocr_reads_20261231_104707/raw_digit_geom.json"
        homography = S / "homography_20261231/mc_pitch_H.npz"
        near_lines = S / "pitch_lines_20261231/mc_near_band_lines.json"
        band_val = S / "pitch_lines_20261231/mc_band_validate.json"
        fixture = DATA / "fixtures/fixture_mc.json"
        ball_final = S / "mc_ball_roi_20261231_101108/ball_final.json"
        ball_lowcands = S / "mc_ball_physics_20261231_100229/ball_lowcands.json"
        title = "Tam vs Marin Catholic Q1 (rebuild v2 59cc237)"
        mp4_name = "tam_vs_mc_q1_rebuild_v2.mp4"

    dn_old_cfg = json.load(open(S / "dn_chain_20261231_110404/dn_config.json"))
    roster = dn_old_cfg["roster"]

    # Create fresh timestamped folders
    feat_dir = S / f"{g}_features_v2_{stamp}"
    ocr_dir = S / f"{g}_ocr_v2_{stamp}"
    chain_dir = S / f"{g}_chain_v2_{stamp}"
    render_dir = S / f"{g}_render_v2_{stamp}"
    for d in (feat_dir, ocr_dir, chain_dir, render_dir):
        d.mkdir(parents=True, exist_ok=True)
    # safe_output.py symlink for tools that import it from root
    shutil.copy2(WT / "src/safe_output.py", feat_dir / "safe_output.py")

    # 1. extract_clean_bands
    bands_dir = feat_dir / f"clean_bands_{stamp}"
    bands_dir.mkdir(exist_ok=True)
    bands_npz = bands_dir / f"{g}_bands.npz"
    run_cmd([PY, "-B", str(WT / "src/extract_clean_bands.py"),
             str(feat_dir), video, str(stitched), str(bands_npz), "--run-dir", str(bands_dir)],
            label=f"{g} extract_clean_bands")

    # 2. cluster_model + kit_v2_A + boxes_5col
    cm_path = bands_dir / f"{g}_cluster_model.json"
    kv_path = bands_dir / "kit_v2_A.json"
    boxes_path = bands_dir / f"{g}_boxes.npy"
    build_cluster_and_kit_v2(bands_npz, stitched, cm_path, kv_path)
    build_boxes_5col(stitched, homography, boxes_path)

    # 3. extract_hair_features
    hair_dir = feat_dir / f"hair_{stamp}"
    hair_dir.mkdir(exist_ok=True)
    hair_npz = hair_dir / f"{g}_hair.npz"
    run_cmd([PY, "-B", str(WT / "src/extract_hair_features.py"),
             str(feat_dir), video, str(stitched), str(hair_npz)],
            env={"FHT_RUN_DIR": str(hair_dir)}, label=f"{g} extract_hair_features")

    # 4. shoe_features
    t0 = time.perf_counter()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] START {g} shoe_features", flush=True)
    shoe_npz = feat_dir / f"{g}_shoe.npz"
    build_shoe_npz(video, stitched, shoe_npz)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] DONE  {g} shoe_features ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 5. rules_features
    t0 = time.perf_counter()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] START {g} rules_features", flush=True)
    T = json.load(open(stitched))
    rf_rows = rf.extract(T["frames"], video, ak.extract_box_3band_features, step=6)
    rf_npz = feat_dir / "rules_features.npz"
    np.savez_compressed(rf_npz, rows=rf_rows)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] DONE  {g} rules_features shape={rf_rows.shape} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 6. seeded_team_assignment (expects root/v5/tracks_cleaned_v5.json + bands/boxes in offline_dir)
    sta_root = feat_dir / "sta_root"
    (sta_root / "v5").mkdir(parents=True, exist_ok=True)
    (sta_root / "_pipeline").mkdir(exist_ok=True)
    os.symlink(stitched, sta_root / "v5/tracks_cleaned_v5.json")
    os.symlink(homography, sta_root / "_pipeline/pitch_H.npz")
    os.symlink(video, sta_root / f"_pipeline/{Path(video).name}")
    shutil.copy2(WT / "src/safe_output.py", sta_root / "safe_output.py")
    tm_dir = feat_dir / f"team_model_{stamp}"
    tm_dir.mkdir(exist_ok=True)
    # Symlink bands + boxes into bands_dir as expected by seeded_team_assignment
    if not (bands_dir / "boxes.npy").exists():
        os.symlink(boxes_path, bands_dir / "boxes.npy")
    run_cmd([PY, "-B", str(WT / "src/seeded_team_assignment.py"),
             str(sta_root), str(bands_dir), "--roster", roster, "--run-dir", str(tm_dir)],
            label=f"{g} seeded_team_assignment")
    tm_json = tm_dir / "team_model.json"

    # 7. player_profiles
    pp_dir = S / f"{g}_player_profiles_v2_{stamp}"
    pp_dir.mkdir(parents=True, exist_ok=True)
    pp_json = pp_dir / "player_profiles.json"
    run_cmd([PY, "-B", str(WT / "src/player_profiles.py"),
             "--video", video, "--tracks", str(stitched), "--roster", roster,
             "--out", str(pp_json), "--run-dir", str(pp_dir)],
            label=f"{g} player_profiles")

    # 8. Incremental per-frame Team A OCR (16 workers)
    run_cmd([PY, "-B", str(WT / "tools/rebuild_ocr_incremental.py"),
             "--video", video, "--tracks", str(stitched),
             "--prev-tracks", str(prev_tracks), "--prev-reads", str(prev_reads), "--prev-geom", str(prev_geom),
             "--out-dir", str(ocr_dir), "--workers", "16"],
            label=f"{g} incremental_ocr")

    # 9. Full identity/rules/umpire chain
    gt_dir = chain_dir / "ground_truth"
    gt_dir.mkdir(exist_ok=True)
    os.symlink(DATA / f"labels/hand/{g}_eval_v6_0_segments.json", gt_dir / "eval_v6_0_segments.json")
    os.symlink(DATA / f"labels/hand/{g}_eval_v6_0_segment_labels.json", gt_dir / "eval_v6_0_segment_labels.json")
    os.symlink(DATA / f"labels/hand/{g}_identity_gt.json", gt_dir / "identity_gt.json")
    if g == "dn":
        for cf in ("eval_v6_0_segment_label_corrections_20261228_212311.json",
                   "eval_v6_0_segment_label_corrections_20261229_061338.json"):
            os.symlink(DATA / "corrections" / cf, gt_dir / cf)
    else:
        os.symlink(DATA / "corrections/identity_gt_corrections_ed_5245_josie_20261229.json",
                   gt_dir / "identity_gt_corrections_ed_5245_josie_20261229.json")

    cfg = {
        "game": g, "video": video, "tracks": str(stitched),
        "ocr_reads": str(ocr_dir / "ocr_A_reads_every_frame.json"),
        "raw_digit_geom": str(ocr_dir / "raw_digit_geom.json"),
        "player_profiles": str(pp_json),
        "homography": str(homography),
        "near_band_lines": str(near_lines),
        "band_validate": str(band_val),
        "roster": roster, "fixture": str(fixture),
        "kit_v2_A": str(kv_path), "boxes_npy": str(boxes_path),
        "bands": str(bands_npz), "cluster_model": str(cm_path),
        "hair": str(hair_npz), "shoe": str(shoe_npz),
        "rules_features": str(rf_npz), "team_model": str(tm_json),
        "ball_final": str(ball_final), "ball_lowcands": str(ball_lowcands),
        "teams": str(raw_teams), "raw_tracks": str(raw_tracks),
    }
    cfg_path = chain_dir / f"{g}_config.json"
    json.dump(cfg, open(cfg_path, "w"), indent=2)

    run_cmd([PY, "-B", str(WT / "tools/run_rebuild_chain.py"),
             "--config", str(cfg_path), "--out-root", str(chain_dir)],
            env={"FHT_HAIR_PATH": str(hair_npz), "FHT_SHOE_PATH": str(shoe_npz)},
            label=f"{g} run_rebuild_chain")

    ump_dir = sorted(chain_dir.glob("rules_umpire_*/umpire"))[-1]
    # 10. Canonical render (--keep-audio)
    mp4_out = render_dir / mp4_name
    run_cmd([PY, "-B", str(WT / "src/render_overlay.py"),
             "--video", video,
             "--tracks", str(ump_dir / f"tracks_local_{g}_umpire.json"),
             "--ball", str(ump_dir / "ball_plausibility.json"),
             "--homography", str(homography),
             "--player-profiles", str(pp_json),
             "--out", str(mp4_out), "--run-dir", str(render_dir),
             "--keep-audio", "--title", title],
            label=f"{g} render_overlay")

    return {"game": g, "feat_dir": str(feat_dir), "ocr_dir": str(ocr_dir),
            "chain_dir": str(chain_dir), "ump_dir": str(ump_dir), "mp4": str(mp4_out)}

if __name__ == "__main__":
    results = {}
    games = sys.argv[1:] if len(sys.argv) > 1 else ["dn", "mc"]
    for g in games:
        results[g] = run_game(g)
    manifest = S / f"rebuild_v2_manifest_{ts()}.json"
    json.dump(results, open(manifest, "w"), indent=2)
    print("ALL_V2_REBUILD_DONE manifest=" + str(manifest), flush=True)
