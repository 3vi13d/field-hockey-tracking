# Dropped-Player Recovery, Blink Metric, and Offline Tracker Tuning

## Diagnosis: Where Missed Ground-Truth Boxes Were Lost

Before changing tracker thresholds, all 115 missed ground-truth boxes on `main` (`2,408 / 2,523` matched at IoU >= 0.5 across Clips 1 to 3) were traced through every stage of the pipeline:

- **Pitch mask drops:** `0` across all 3 clips.
- **Kit-split drops:** `0` across all 3 clips.
- **Stitcher drops:** `0` across all 3 clips.
- **Raw YOLO (`conf >= 0.10`) oracle ceiling:** `2,400 / 2,523` (Clip 1 `801/821`, Clip 2 `830/900`, Clip 3 `769/802`). Most remaining misses at IoU 0.5 are frames where a full-body detection overlaps a tile-seam half-body label with IoU 0.2 to 0.49 rather than an actual on-screen disappearance.
- **BoT-SORT drops:** `27` labelled boxes were detected by YOLO (`conf >= 0.10`, IoU >= 0.5) yet dropped by BoT-SORT, and `18` interpolated boxes drifted below IoU 0.5 during camera pan.

### Root Cause
1. **`fuse_score: True` in BoT-SORT:** Ultralytics BoT-SORT multiplies the IoU matrix by detection confidence (`cost = 1 - IoU * conf`). For crouching, lunging, sprinting, or far-side players whose YOLO confidence dips to `0.25 to 0.45`, even a clean `IoU = 0.60` overlap gets `cost = 1 - 0.18 = 0.82 > match_thresh (0.80)` and is rejected, causing the track to drop or fragment into a new ID.
2. **Uncompensated linear gap interpolation:** Internal gap filling in `src/stitch_tracks.py` interpolated raw image coordinates linearly without subtracting the already-estimated cumulative camera pan, causing interpolated boxes to lag during pan.

## Changes

- **`configs/botsort_nogmc.yaml`:** Set `fuse_score: False` so first-stage Hungarian association uses pure IoU (keeping `track_high_thresh: 0.25`, `track_low_thresh: 0.1`, `match_thresh: 0.8`).
- **`src/track_players.py`:** Added optional `--dets_in` flag to replay cached per-frame detections (`--dets_out` format) through BoT-SORT offline in ~2.7 s per clip without re-running YOLO.
- **`src/stitch_tracks.py`:** Upgraded internal gap interpolation (`--interp_max_gap`) to interpolate in pan-stabilized coordinates using the existing cumulative `cum` pan trajectory before projecting back to image coordinates.
- **`src/eval_tracks.py`:** Added `blinks` (unmatched GT boxes inside a gap of <= 5 label frames between matched frames), `single_frame_blinks` (gap == 1), `dropouts` (unmatched GT boxes where no tracker box overlaps with IoU >= 0.1, measuring true on-screen disappearance), `dropout_blinks`, and optional `--k_lo` / `--k_hi` slice flags for held-out evaluation.
- **`tests/test_player_recovery.py`:** Unit tests covering the blink/dropout metrics, slice evaluation, and pan-compensated interpolation.

## 3-Clip Benchmark (`eval_tracks.py`, IoU 0.5)

Workload: all three 30 s 1080p 30 fps broadcast clips (2,523 labelled boxes total; held-out slice `k = 100..149`). Executed sequentially on an 8-core Intel Xeon CPU.
Regression threshold: post-detection CPU runtime within +10% of `111.6 s`, no clip loses > 5 matched boxes, full swaps <= 50, held-out swaps <= 14, cross-team collisions <= 5.

| Clip | Metric | `main` baseline | PR #10 | Delta |
|---|---|---|---|---|
| Clip 1 | Matched / GT | 800 / 821 | **803 / 821** | +3 |
| Clip 1 | Full swaps / Held-out swaps | 14 / 5 | **13 / 4** | -1 / -1 |
| Clip 1 | Dominant coverage | 75.0% | **83.8%** | +8.8 pp |
| Clip 1 | Cross-team collisions | 0 | 1 | +1 |
| Clip 1 | Blinks / Dropouts (dropout blinks) | 20 / 1 (0) | **18 / 0 (0)** | -2 / -1 (0) |
| Clip 2 | Matched / GT | 844 / 900 | **850 / 900** | +6 |
| Clip 2 | Full swaps / Held-out swaps | 20 / 3 | **11 / 1** | -9 / -2 |
| Clip 2 | Dominant coverage | 74.1% | **88.1%** | +14.0 pp |
| Clip 2 | Cross-team collisions | 3 | **1** | -2 |
| Clip 2 | Blinks / Dropouts (dropout blinks) | 54 / 4 (4) | **48 / 2 (2)** | -6 / -2 (-2) |
| Clip 3 | Matched / GT | 764 / 802 | **770 / 802** | +6 |
| Clip 3 | Full swaps / Held-out swaps | 16 / 6 | **15 / 3** | -1 / -3 |
| Clip 3 | Dominant coverage | 81.8% | **82.9%** | +1.1 pp |
| Clip 3 | Cross-team collisions | 2 | 2 | 0 |
| Clip 3 | Blinks / Dropouts (dropout blinks) | 32 / 3 (3) | **26 / 0 (0)** | -6 / -3 (-3) |
| **Total** | **Matched / GT** | **2,408 / 2,523** | **2,423 / 2,523** | **+15** |
| **Total** | **Full swaps** | **50** | **39** | **-11 (-22.0%)** |
| **Total** | **Held-out swaps (`k=100..149`)** | **14** | **8** | **-6 (-42.9%)** |
| **Total** | **Weighted dominant coverage** | **76.8%** | **85.0%** | **+8.2 pp** |
| **Total** | **Cross-team collisions** | **5** | **4** | **-1** |
| **Total** | **Blinks (gap <= 5)** | **106** | **92** | **-14 (-13.2%)** |
| **Total** | **Dropouts / Dropout blinks (IoU < 0.1)** | **8 / 7** | **2 / 2** | **-75.0% / -71.4%** |

## Runtime (8-core Intel Xeon CPU, sequential)

- Offline BoT-SORT replay (`track_players.py --dets_in`): Clip 1 `2.82 s`, Clip 2 `2.61 s`, Clip 3 `2.78 s`.
- Post-detection pipeline (`pitch_mask` + `adaptive_kit_v3` + `stitch_tracks --cluster_stitch --appearance --reid_mode part_hf`):
  - Clip 1: `14.0 s` + `7.8 s` + `19.1 s` = `40.9 s`
  - Clip 2: `12.9 s` + `7.3 s` + `19.8 s` = `40.0 s`
  - Clip 3: `13.7 s` + `8.0 s` + `14.2 s` = `35.9 s`
  - **Total post-detection runtime:** `116.9 s` vs `111.6 s` baseline (`+4.7%`, within the `+10%` regression threshold).
