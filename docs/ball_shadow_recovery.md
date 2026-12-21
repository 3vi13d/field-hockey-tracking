# Tree-Shadow Ball Recovery Without New Labels and Scoreboard Exclusion Polygon

## Overview

Adds three modular improvements on top of `src/ball_physics_filter.py` (PR #9):

1. **Static exclusion polygon (`--exclude_poly`, `configs/scoreboard_polygon_example.json`):** ported cleanly from PR #5 into `src/ball_physics_filter.py` so static overlay regions (such as a broadcast scoreboard) are dropped before physics filtering.
2. **Trajectory-gated low-confidence acceptance (`accept_low_conf_candidates`, optional `--low_conf_cands`):** accepts low-confidence ball detections (`0.12 to 0.25`) only inside tight spatial gates along an already-locked track (interior gaps and 1-step extensions).
3. **Targeted native-scale 640x640 ROI re-detection (`src/ball_roi_redetect.py`):** runs the fine-tuned ball detector only on missed interior gap frames (`gap <= 25`, anchor speed `<= 45 px/frame`), cropping a native 1:1 640x640 window centered on the linearly predicted ball position and accepting hits within `30 px` at `conf >= 0.15`, followed by spike rejection and short-gap interpolation (`max_gap=6`).

### Key Engineering Finding on Shadow Enhancement
An oracle crop ablation on all 28 missed visible Clip 3 ball frames showed that **native 1:1 640x640 raw crops** outperformed synthetic shadow-brightening transforms:
- `640_raw` (native 1:1 crop, no transform): **9 / 28** recovered at `conf >= 0.08` (4 at `>= 0.15`)
- `640_clahe`: 5 / 28
- `640_gamma1.5`: 3 / 28
- `640_gamma2.0`: 2 / 28
- `320x320` upscaled 2x to 640 with CLAHE: weaker because upscaling doubles the ball's apparent pixel size relative to the 1:1 tiled training distribution.

`src/ball_roi_redetect.py` therefore defaults to `--enhance none` and `--crop_size 640`, while exposing `--enhance {none,clahe,gamma}` for future experiments.

## Benchmarks

### 1. Full-Rate 30-fps Clips (Clips 1 to 3, with `--interp_max_gap 6`)

| Mode | Clip 1 (130 vis) | Clip 2 (119 vis) | Clip 3 (122 vis) | Total (371 vis) | Teleports (>100 px/f) |
|---|---|---|---|---|---|
| PR #9 baseline (`interp=6`) | 112/130 (86.2%) err 5 (1w, 4fp) | 107/119 (89.9%) err 3 (2w, 1fp) | 93/122 (76.2%) err 3 (1w, 2fp) | 312/371 (84.1%) err 11 | 0 |
| + Scoreboard `--exclude_poly` | 112/130 (86.2%) **err 4 (0w, 4fp)** | 107/119 (89.9%) err 3 (2w, 1fp) | 93/122 (76.2%) err 3 (1w, 2fp) | 312/371 (84.1%) **err 10** | 0 |
| + Low-conf (`0.15`) only | 113/130 (86.9%) err 5 (1w, 4fp) | 107/119 (89.9%) err 5 (2w, 3fp) | 95/122 (77.9%) err 5 (1w, 4fp) | 315/371 (84.9%) err 15 | 0 |
| **+ Scoreboard poly + 640 ROI (`conf>=0.15, gate=30`)** | **118/130 (90.8%) err 4 (0w, 4fp)** | **107/119 (89.9%)** err 6 (2w, 4fp) | **101/122 (82.8%) err 4 (1w, 3fp)** | **326/371 (87.9%, +14)** err 14 | **0** |

### 2. Held-Out 5-fps Evaluation Sets (Zero Regression on Home)

| Mode (`interp=1` step) | Grand Home (180 vis) | Home Pink (25 vis) | Away (49 vis) |
|---|---|---|---|
| PR #9 baseline | 113/180 (62.8%) err 5 | 14/25 err 1 | 23/49 err 15 |
| + Trajectory-gated low-conf (`0.15`) | **114/180 (63.3%) err 5** | **14/25 err 1** | **24/49 err 15** |
| + Trajectory-gated low-conf (`0.12`) | **117/180 (65.0%) err 5** | **14/25 err 1** | 24/49 err 16 |

## Runtime (8-core Intel Xeon CPU, sequential)

- `ball_physics_filter.py` (with `--exclude_poly` and optional low-conf acceptance): `< 10 ms` per 1,020-frame clip.
- `ball_roi_redetect.py` (native 640x640 ROI re-detection on interior gap frames only):
  - Clip 1: `307` crops in `18.76 s` (`61.1 ms/crop`)
  - Clip 2: `216` crops in `13.63 s` (`63.1 ms/crop`)
  - Clip 3: `281` crops in `16.74 s` (`59.6 ms/crop`)
  - Roughly 1/6th of the cost of a full-frame tiled pass, and strictly opt-in via `src/ball_roi_redetect.py`.
