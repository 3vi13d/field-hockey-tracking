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
