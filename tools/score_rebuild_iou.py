#!/usr/bin/env python3
"""Score a freshly rebuilt game against original hand-labeled segments & identity_gt
using IoU-based physical-player matching (orig (fi, orig_tid) bbox -> rebuilt (fi, new_tid))."""
import argparse, json, os, pickle, subprocess, sys
from pathlib import Path

def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, aa + ab - inter)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", choices=["dn", "mc"], required=True)
    ap.add_argument("--chain-dir", required=True)
    ap.add_argument("--orig-tracks", required=True)
    ap.add_argument("--rebuilt-tracks", required=True)
    ap.add_argument("--rebuilt-drawn", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--iou-thresh", type=float, default=0.50)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chain_dir = Path(args.chain_dir)

    orig_T = json.load(open(args.orig_tracks))
    new_T = json.load(open(args.rebuilt_tracks))
    drawn_obj = pickle.load(open(args.rebuilt_drawn, "rb"))
    drawn_new = drawn_obj["drawn"] if isinstance(drawn_obj, dict) and "drawn" in drawn_obj else drawn_obj

    # Collect frames needed by segments + identity_gt
    segs = json.load(open(chain_dir / "ground_truth/eval_v6_0_segments.json"))["segments"]
    gt = json.load(open(chain_dir / "ground_truth/identity_gt.json"))
    needed_frames = set()
    for s in segs:
        for fi in range(s["start"], s["end"] + 1):
            needed_frames.add(fi)
    for item in gt.get("identity", []):
        for fi in item.get("frames", []):
            needed_frames.add(fi)

    new_idx = {}
    for f in new_T["frames"]:
        fi = f["win_frame"]
        if fi in needed_frames:
            new_idx[fi] = f["tracks"]

    remapped_frames = []
    remapped_drawn = {}
    matched_boxes = 0
    total_boxes = 0
    iou_sum = 0.0

    for f in orig_T["frames"]:
        fi = f["win_frame"]
        if fi not in needed_frames:
            continue
        cands = new_idx.get(fi, [])
        out_tracks = []
        for ot in f["tracks"]:
            total_boxes += 1
            ob = ot["bbox"]
            best_i = 0.0
            best_nt = None
            for nt in cands:
                v = iou(ob, nt["bbox"])
                if v > best_i:
                    best_i = v
                    best_nt = nt
            if best_nt is not None and best_i >= args.iou_thresh:
                matched_boxes += 1
                iou_sum += best_i
                nt_copy = dict(best_nt)
                nt_copy["orig_new_tid"] = best_nt["track_id"]
                nt_copy["track_id"] = ot["track_id"]
                out_tracks.append(nt_copy)
                dval = drawn_new.get((fi, best_nt["track_id"]))
                if dval is not None:
                    remapped_drawn[(fi, ot["track_id"])] = dval
        remapped_frames.append({"win_frame": fi, "tracks": out_tracks})

    match_rate = matched_boxes / max(1, total_boxes)
    mean_iou = iou_sum / max(1, matched_boxes)
    print(f"[{args.game}] IoU match (>={args.iou_thresh}): {matched_boxes}/{total_boxes} ({100*match_rate:.1f}%), mean_iou={mean_iou:.3f}, remapped_drawn_keys={len(remapped_drawn)}")

    # Build a temporary scorer workspace using symlinks to chain_dir/ground_truth + safe_output.py
    work = out_dir / "scorer_ws"
    (work / "v5").mkdir(parents=True, exist_ok=True)
    if not (work / "ground_truth").exists():
        os.symlink(chain_dir / "ground_truth", work / "ground_truth")
    if not (work / "safe_output.py").exists():
        os.symlink(chain_dir / "safe_output.py", work / "safe_output.py")
    json.dump({"frames": remapped_frames}, open(work / "v5/tracks_cleaned_v5.json", "w"))
    remapped_pkl = out_dir / f"{args.game}_remapped_drawn.pkl"
    pickle.dump({"drawn": remapped_drawn}, open(remapped_pkl, "wb"))

    wt = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{work}:{wt}/src"
    env["FHT_RUN_DIR"] = str(out_dir / "score_out")
    (out_dir / "score_out").mkdir(exist_ok=True)

    if args.game == "dn":
        cmd = [sys.executable, "-B", "-c", f"""
import sys, json, pickle
sys.path.insert(0, {str(wt / "patches")!r})
import score_names_dn_v2 as sd
drawn = pickle.load(open({str(remapped_pkl)!r}, 'rb'))['drawn']
s = sd.score(drawn)
corr = sd.score_corrections(drawn) if 'identity' in sd.GT else []
cov = sd.coverage_cases(drawn) if 'identity' in sd.GT else []
out = {{
    'label': 'dn_rebuild_iou',
    'precision': s['precision'], 'precision_num': s['precision_num'], 'precision_den': s['precision_den'], 'precision_ci95': s['precision_ci95'],
    'coverage': s['coverage'], 'coverage_num': s['coverage_num'], 'coverage_den': s['coverage_den'], 'coverage_ci95': s['coverage_ci95'],
    'mixed_named': s['mixed_named'], 'mixed_n': s['mixed_n'],
    'wrong': s['wrong'],
    'corrections_passed': sum(r['passed'] for r in corr), 'corrections_n': len(corr),
    'corrections': corr,
    'coverage_cases': cov,
    'label_correction_files': s['label_correction_files'],
}}
json.dump(out, open({str(out_dir / "dn_score_iou.json")!r}, 'w'), indent=2)
print('DN P:', s['precision'], f"{{s['precision_num']}}/{{s['precision_den']}}", s['precision_ci95'],
      'C:', s['coverage'], f"{{s['coverage_num']}}/{{s['coverage_den']}}", s['coverage_ci95'],
      'mixed:', s['mixed_named'], '/', s['mixed_n'],
      'corr:', sum(r['passed'] for r in corr), '/', len(corr))
print('  wrong:', s['wrong'])
print('  corr fails:', [r for r in corr if not r['passed']])
print('  label_correction_files:', s['label_correction_files'])
"""]
    else:
        # Check how score_names_mc.py accepts CLI args or run its score() directly
        cmd = [sys.executable, "-B", "-c", f"""
import sys, json, pickle
sys.path.insert(0, {str(wt / "patches")!r})
import score_names_mc as sm
drawn = pickle.load(open({str(remapped_pkl)!r}, 'rb'))['drawn']
s = sm.score(drawn)
corr = sm.score_corrections(drawn)
cov = sm.coverage_cases(drawn)
out = {{
    'label': 'mc_rebuild_iou',
    'precision': s['precision'], 'precision_num': s['precision_num'], 'precision_den': s['precision_den'], 'precision_ci95': s['precision_ci95'],
    'coverage': s['coverage'], 'coverage_num': s['coverage_num'], 'coverage_den': s['coverage_den'], 'coverage_ci95': s['coverage_ci95'],
    'mixed_named': s['mixed_named'], 'mixed_n': s['mixed_n'],
    'wrong': s['wrong'],
    'corrections_passed': sum(r['passed'] for r in corr), 'corrections_n': len(corr),
    'corrections': corr,
    'coverage_cases': cov,
    'identity_correction_files': sm.IDENTITY_CORRECTION_FILES,
}}
json.dump(out, open({str(out_dir / "mc_score_iou.json")!r}, 'w'), indent=2)
print('MC P:', s['precision'], f"{{s['precision_num']}}/{{s['precision_den']}}", s['precision_ci95'],
      'C:', s['coverage'], f"{{s['coverage_num']}}/{{s['coverage_den']}}", s['coverage_ci95'],
      'mixed:', s['mixed_named'], '/', s['mixed_n'],
      'corr:', sum(r['passed'] for r in corr), '/', len(corr))
print('  wrong:', s['wrong'])
print('  corr fails:', [r for r in corr if not r['passed']])
"""]
    r = subprocess.run(cmd, cwd=str(work), env=env, text=True, capture_output=True)
    print(r.stdout)
    if r.stderr:
        print("STDERR:", r.stderr)
    sys.exit(r.returncode)

if __name__ == "__main__":
    main()
