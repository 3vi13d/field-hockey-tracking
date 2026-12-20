# Pitch homography and homography-gated stitching (experiment)

## Audience
This document is for engineers evaluating tracking modifications, camera motion compensation, and pitch coordinate transforms.

## Status
PR left open and unmerged as an experiment. The default tracking and stitching pipeline is unchanged.

## Architecture
The purpose of this experiment is to estimate camera motion as a full homography (replacing the current per-frame translation pan compensation). This allows track stitching to gate candidate links in a camera-stabilised, optionally pitch-metric coordinate system, and allows player positions to be projected into 2D pitch coordinates.

The core implementation is in `src/pitch_homography.py`:

1. **Per-frame camera homographies:** Shi-Tomasi corners are detected on the green turf with detected player bounding boxes masked out. Points are tracked to the next frame using pyramidal Lucas-Kanade optical flow with forward-backward consistency checks, followed by a RANSAC homography fit. Computations run at half resolution and are scaled back to original image space.
2. **Overlapping keyframe chain:** Keyframes are chosen every 15 frames. Each keyframe is registered directly to the next keyframe using the same feature matching and RANSAC routine. Keyframe-to-keyframe homographies are sequentially multiplied (never averaged) to map each keyframe back to frame 0. In-between frames are tied to their preceding keyframe via the short consecutive-frame chain. If any keyframe pair fails quality validation, the consecutive chain is used as a fallback for that segment.
3. **Optional venue calibration:** A small JSON file defines hand-picked field-plane correspondences mapping image coordinates `(u, v)` on the reference frame to metric coordinates `(X_m, Y_m)` (for example, intersections of yard lines and hash marks). The resulting transform `H_ref` maps the reference frame to pitch metres and propagates across all frames via the camera motion chain.

The CLI tool in `src/pitch_homography.py` provides four subcommands: `motion`, `calibrate`, `project`, and `drift`.

`src/stitch_tracks.py` introduces two optional flags:
* `--homography <motion.npz>`: Maps track positions to the reference frame using per-frame homographies before gating links.
* `--pitch_ref <npy or JSON>`: Further maps reference coordinates into pitch metres (requires `--homography`).

When these flags are omitted, default stitcher behaviour is strictly preserved.

## Camera-motion accuracy
Accuracy was measured across sliding windows by computing the pixel error between the chained homography and a direct image registration over the same window. The table below lists median errors in pixels:

| Clip | 1 s window (30 frames) | 2 s window (60 frames) |
| :--- | :--- | :--- |
| Clip 1 | 0.61 px | 0.96 px |
| Clip 2 | 0.51 px | 0.60 px |
| Clip 3 | 0.58 px | 0.81 px |

By comparison, chaining consecutive per-frame transforms without keyframes accumulated much larger drift:
* Clip 1: 2.01 px (1 s) / 2.98 px (2 s)
* Clip 2: 3.66 px (1 s) / 7.21 px (2 s)
* Clip 3: 2.26 px (1 s) / 4.45 px (2 s)

Runtime for the keyframe approach is approximately 21 to 23 s per clip (roughly 1000 frames) on CPU.

Note on outliers: On Clip 1, several early windows encounter large registration errors (reaching up to approximately 280 px), which pulls the 90th percentile (p90) error at 2 s to 102.66 px, even though median values across the clip remain sub-pixel.

## Stitcher results
Evaluation on full clips across all labelled frames comparing the baseline stitcher against homography-gated stitching:

| Clip | Baseline matched | Baseline switches | `--homography` matched | `--homography` switches |
| :--- | :--- | :--- | :--- | :--- |
| Clip 1 | 798/821 | 15 | 798/821 | 16 |
| Clip 2 | 807/900 | 24 | 807/900 | 23 |
| Clip 3 | 750/802 | 21 | 750/802 | 22 |
| **Total** | **2355** | **60** | **2355** | **61** |

Gating track links using the estimated homography leaves total matched ground-truth boxes unchanged (2355) and ID switches virtually unchanged (60 baseline vs 61 with homography). It provides no measurable improvement to tracking continuity.

## Metric pitch calibration
Fully automatic detection of painted field lines (yard lines and sidelines) was tested using top-hat morphological filtering, Hough transforms, LSD line segment detection, and clustering. This automatic detection proved unreliable: turf lines are faint in two of the test clips and are easily degraded by compression artefacts, field texture variations, and player shadows.

Because automatic detection failed, manual multi-point field calibration was implemented via `--pitch_ref`. However, a top-down minimap inspection on Clip 1 showed that the manual 4-point correspondences still need adjustments before they align cleanly. Metric pitch coordinates are therefore not yet verified.

## Decision
Keep this PR open and unmerged as a reference experiment. 

While the camera homography chain achieves sub-pixel median accuracy over 1 to 2 second windows, using it as a spatial gate in the stitcher did not improve tracking metrics, and fully automatic pitch calibration remains unsolved. The default pipeline stays on translation-based pan compensation.

## Usage

```bash
python src/pitch_homography.py motion --video data/clip1.mp4 --tracks outputs/tracks.json --out outputs/motion_clip1.npz
python src/pitch_homography.py drift --video data/clip1.mp4 --motion outputs/motion_clip1.npz --tracks outputs/tracks.json --lags 30,60
python src/pitch_homography.py calibrate --points data/calib_clip1.json --out outputs/calib_clip1_H.json
python src/pitch_homography.py project --motion outputs/motion_clip1.npz --calib outputs/calib_clip1_H.json \
    --tracks outputs/tracks_stitched.json --out outputs/tracks_pitch.json

# stitcher with homography gating (optional), and with metric pitch gating (optional)
python src/stitch_tracks.py --inp outputs/tracks_split.json --team_json outputs/teams_split.json \
    --out outputs/tracks_stitched.json --min_run 8 --max_gap 60 --gate_max 2.0 --homography outputs/motion_clip1.npz
python src/stitch_tracks.py --inp outputs/tracks_split.json --team_json outputs/teams_split.json \
    --out outputs/tracks_stitched_pitch.json --min_run 8 --max_gap 60 --gate_max 2.0 \
    --homography outputs/motion_clip1.npz --pitch_ref outputs/calib_clip1_H.json
```

## One-frame anchor calibration

Automatic detection of painted field lines was unreliable on faint multi-use turf, so metric pitch coordinates instead derive from one anchor frame per clip (or a reusable venue preset when the camera is fixed).

The tool `src/anchor_calibration.py` provides four subcommands:
- `click`: Opens an interactive OpenCV window on an anchor frame to label landmarks (left-click a landmark, enter pitch coordinates in the terminal, or use `--landmarks`; keys: `u` undo, `r` reset, `s` save, `q` quit).
- `fit`: Headless tool that computes a preset from `--points "u,v,X,Y;..."` or an existing `--anchor_json`.
- `project`: Projects stitched tracks to pitch metres using a preset and motion homographies from `src/pitch_homography.py`, adding `pitch_xy_m` to foot locations and ball detections.
- `check`: Summarises projected coordinates, including percentiles and the percentage of points within pitch bounds plus a margin.

Preset JSON files store the venue name, anchor frame, image size, pitch size, origin description, landmark points, and `H_ref` (anchor pixels to pitch metres). Camera homographies from the keyframe chain map each frame to the anchor frame, allowing a single anchor calibration to project the entire clip.

```bash
python src/anchor_calibration.py click --video data/clip1.mp4 --anchor_frame 0 --out configs/venue.json
python src/anchor_calibration.py fit --anchor_json configs/anchor_example.json --out outputs/venue_H.json
python src/anchor_calibration.py project --anchor_json configs/anchor_example.json --motion outputs/motion_clip1.npz --tracks outputs/tracks_stitched.json --out outputs/tracks_pitch.json
python src/anchor_calibration.py check --tracks outputs/tracks_pitch.json --x_range=-45.7,45.7 --y_range=-19.4,35.6
```

The example preset `configs/anchor_example.json` uses Clip 1 frame 0 and assumes standard NFHS high-school American football hash spacing of 16.256 m (53 ft 4 in), 5-yard (4.572 m) intervals, X = 0 at the 50-yard line, and Y = 0 at the near hash row:

| Landmark | Pixel (u, v) | Pitch (X, Y) m |
| :--- | :--- | :--- |
| 50-yard line x near hash | (1441.1, 857.4) | (0.0, 0.0) |
| 30-yard line x near hash | (602.0, 722.6) | (18.288, 0.0) |
| 40-yard line x far hash | (1732.3, 608.8) | (9.144, 16.256) |
| 20-yard line x far hash | (592.4, 569.5) | (27.432, 16.256) |

### Results and accuracy

- Fit: 4 points, RMS 0.000 m (exact fit for four points, so this is not an accuracy measure).
- Projection: Clip 1 processed 15,585 track boxes across 1,018 frames with zero non-finite values. Runtime was 69.7 to 72.8 ms per clip (about 0.07 ms per frame), adding negligible overhead.
- Bounds check: X percentiles (p1/p50/p99) were 0.77 / 19.57 / 68.28 m (range -14.05 to 76.30 m); Y percentiles were 3.52 / 20.92 / 30.76 m (range -7.84 to 31.83 m). 94.8% of detections fall within `[-45.7, 45.7]` m in X and `[-19.4, 35.6]` m in Y with a 5 m margin (99.1% within default bounds `[0, 91.4]` by `[0, 55.0]` m).

Caveat: The 4-point fit reproduces its inputs exactly, but the remaining four known yard-line and hash intersections in the frame deviate by several metres (for example, the 20-yard line x near hash projects to roughly 41.2 m instead of 27.4 m). A least-squares fit across all eight intersections yields an RMS of 2.17 m (max 2.99 m). Metric scale from these landmarks is not yet accurate enough for distance or speed calculations. Potential causes include landmark labelling errors, assumed hash spacing, or pixel picking accuracy. The PR remains open and unmerged as an experiment, and the default pipeline is unchanged.
