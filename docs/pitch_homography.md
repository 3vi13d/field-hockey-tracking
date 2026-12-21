# Pitch homography, white-line pitch calibration and off-pitch filtering

## Audience
This document is for engineers working on tracking, camera motion compensation, pitch coordinates and pitch-coordinate statistics. It assumes familiarity with the tracking pipeline in `src/` and with planar homographies.

## Status
Open for review, not merged. All additions are opt-in. When the new subcommands and flags are not used, the default tracking and stitching pipeline is unchanged.

## Pitch geometry
The home pitch is a regulation field hockey pitch of 100 x 60 yards (91.44 x 54.864 m) laid over an NFHS American football field. Pitch coordinates are in yards:

| Item | Value |
| :--- | :--- |
| Goal lines (X) | X = 0 and X = 100 yd |
| Football sidelines (Y) | Y = 0 (near) and Y = 53.333 yd (far) |
| NFHS hash rows (Y) | Y = 17.778 yd and Y = 35.556 yd |
| Field hockey sidelines (Y) | Y = -3.333 yd and Y = 56.667 yd (10 ft outside each football sideline) |
| Goal mouth | 4 yd wide, centred at Y = 26.667 yd |
| Shooting circles | 16 yd (solid) and 21 yd (dashed) from each goal post |

The field hockey sidelines run just inside the row of sideline cones, not through them. The off-pitch filter adds a margin (default 1.5 yd) so players taking sideline hit-ins or corner hits are kept.

The camera is not in a fixed position from game to game. Only the ground geometry above is shared between clips; every clip fits its own homography to its own painted white lines, so small differences in tripod position, tilt or zoom are absorbed per clip.

## White-line pitch homography
`src/pitch_homography.py white_lines` computes an image-to-pitch homography for every frame of a clip:

1. **White-line response.** A top-hat filter plus saturation and brightness thresholds finds painted white pixels on the turf. Sub-pixel line centres are found by searching perpendicular to each projected model line and fitting a parabola to the ridge.
2. **Independent keyframe initialisation.** On the first frame, the far football sideline and the 5-yard lines are detected, one yard line is identified from a single rough hint (`--anchor_yard` and a pixel `--anchor_uv` on or near that line), and a coarse search places the near hash row. No camera pose is shared between clips.
3. **Exact-pixel refinement.** The homography is refined directly against all visible white lines (5-yard lines, both football sidelines and both hash rows) with `scipy.optimize.least_squares` and a soft-L1 loss. Residuals are exact perpendicular distances in image pixels between detected line centres and the projected model lines.
4. **Per-frame tracking.** Between keyframes, the homography is propagated with turf-masked sparse Lucas-Kanade flow and RANSAC. Every 15 frames (or sooner if a flow step is poor) the frame is re-anchored to its own white lines, and the correction is blended back across the interval so there are no jumps.

Output `.npz`: `H_img_to_pitch_yd` and `H_img_to_pitch_m`, each (N, 3, 3), plus `fps`.

### Accuracy and runtime (CPU)
Median perpendicular pixel error against the painted white lines, measured at keyframes:

| Clip | Median error | Range across clip | Total time | Per frame p50 / p95 |
| :--- | :--- | :--- | :--- | :--- |
| Clip 1 | 0.94 px | 0.87 to 1.02 px | 12.1 s | 8.1 / 42.8 ms |
| Clip 2 | 1.16 px | 1.02 to 1.44 px | 12.7 s | 8.3 / 46.1 ms |
| Clip 3 | 1.04 px | 0.93 to 1.76 px | 13.0 s | 8.3 / 45.4 ms |

Each clip has about 1,020 frames. This solver replaces the earlier one-frame 4-point anchor on this branch, which was not accurate enough for metric distances.

## Off-pitch filtering and pitch coordinates
`src/pitch_homography.py filter_off_pitch` projects the foot point (middle of the bottom edge) of every track box to pitch yards, adds `pitch_yd` and `pitch_xy_m` to each box, and drops boxes whose foot point is outside the 100 x 60 yd pitch polygon plus `--margin_yd` (default 1.5).

Results on the stitched tracks with a 1.5 yd margin:

| Clip | Boxes removed | Labelled true positives lost | Precision before / after | Recall |
| :--- | :--- | :--- | :--- | :--- |
| Clip 1 | 1,415 | 0 | 0.310 / 0.336 | 0.989, unchanged |
| Clip 2 | 271 | 0 | 0.383 / 0.389 | 0.967, unchanged |
| Clip 3 | 511 | 0 | 0.296 / 0.305 | 0.965, unchanged |
| Total | 2,197 | 0 | | |

No labelled true positive was lost at any margin from 0.0 to 2.0 yd. Projection plus filtering takes 0.04 to 0.09 ms per frame.

`in_shooting_circle` tests whether a pitch point is inside the 16 yd shooting circle at either end, and `pitch_polygon_yd` returns the pitch corners for drawing or other checks.

## Camera-motion chain (existing)
The `motion`, `calibrate`, `project` and `drift` subcommands are unchanged. Shi-Tomasi corners on the turf are tracked with pyramidal Lucas-Kanade flow, keyframes every 15 frames are registered directly to limit drift, and `G[t]` maps frame t to frame 0. Median camera-motion error over 1 s / 2 s windows: Clip 1 0.61 / 0.96 px, Clip 2 0.51 / 0.60 px, Clip 3 0.58 / 0.81 px, at about 21 to 23 s per clip on CPU.

`src/stitch_tracks.py` keeps two optional flags:
* `--homography <motion.npz>`: maps track positions to the reference frame using per-frame homographies before gating links.
* `--pitch_ref <npy or JSON>`: further maps reference coordinates into pitch metres (requires `--homography`).

With these flags omitted, the stitcher behaves exactly as on `main`. Homography gating left matched ground-truth boxes unchanged (2,355) and ID switches nearly unchanged (60 baseline vs 61).

`src/anchor_calibration.py` is kept as an optional manual tool for clicking landmarks on one frame. Its 4-point example preset was removed because it was not accurate enough for metric distances; use `white_lines` for pitch coordinates.

## Usage

```bash
# per-frame image-to-pitch homography from the painted white lines
python src/pitch_homography.py white_lines --video data/clip1.mp4 --anchor_yard 25 --anchor_uv 993,787 \
    --out outputs/pitch_H_clip1.npz

# pitch coordinates and off-pitch filtering
python src/pitch_homography.py filter_off_pitch --tracks outputs/tracks_stitched.json \
    --homography outputs/pitch_H_clip1.npz --margin_yd 1.5 --out outputs/tracks_pitch.json

# camera-motion chain (unchanged)
python src/pitch_homography.py motion --video data/clip1.mp4 --tracks outputs/tracks.json --out outputs/motion_clip1.npz
python src/pitch_homography.py drift --video data/clip1.mp4 --motion outputs/motion_clip1.npz --tracks outputs/tracks.json --lags 30,60
```

## Limitations
- The white-line solver assumes a multi-use field with visible painted 5-yard lines and hash rows, and needs one rough hint for the yard number of one visible yard line.
- Painted red arcs on some multi-use fields belong to other sports (for example lacrosse) and are not the field hockey shooting circles; the overlay draws the regulation 16 yd and 21 yd circles from the goal line.
- Distances and speeds from pitch coordinates are a first pass and have not been checked against an independent measurement.
