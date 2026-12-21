# Physics-Based Ball Track Filter and Short-Gap Interpolation

## Overview
`src/ball_physics_filter.py` adds a standalone, importable post-processing filter that removes physically impossible single-frame and multi-frame false-positive teleports from a per-frame ball track while preserving fast drives and home-ground recall, followed by optional short-gap linear interpolation.

### Rules
1. **Max physical speed gate with trajectory-continuity lookahead (`--max_speed 85.0`, `--bounce_lookahead 15`):**
   Rejects detections whose implied speed from the last confirmed ball position exceeds `max_speed` px/frame. Before allowing a re-lock onto a distant location, the filter looks ahead up to `bounce_lookahead` frames: if the original trajectory resumes nearby, the distant excursion (whether 1 frame or a multi-frame cluster) is dropped as a bounce-back false positive.
2. **Multi-frame re-lock confirmation (`--relock_min_frames 2`, `--relock_max_gap 4`, `--gap_relock 10`, `--relock_dist 150.0`):**
   After a real occlusion gap or an impossible jump where the old trajectory does not resume, requires at least 2 spatially consistent detections (moving `<= max_speed` px/frame) before re-locking onto a distant new position so a lone stray false positive cannot draw a line across the pitch.
3. **Bounce-back spike post-pass (`--max_spike_len 3`, `--spike_dev 120.0`, `--spike_win 15`):**
   Drops any remaining 1-to-3 frame outlier run that deviates by more than `spike_dev` px from the straight line connecting clean neighbours on both sides.
4. **Optional short-gap linear interpolation (`--interp_max_gap 6`, `--interp_max_speed 30.0`):**
   After physics filtering removes impossible jumps, linearly interpolates short missing gaps (such as brief tree-shadow dropouts) up to `interp_max_gap` frames when the implied speed between clean anchors is `<= interp_max_speed` px/frame.

## Benchmarks

### 1. Held-out 5-fps Evaluation Sets (Home Set A, Home Set B, Home Pink, Grand Home, Away)
Zero regression on home-ground ball recall.

| Eval Set | Baseline (recall / err) | Physics only (`interp=0`) | Physics + short-gap interp (`interp=1` step) |
|---|---|---|---|
| Home Set A | 42/83 (50.6%) / 3 err (1w, 2fp) | **42/83 (50.6%) / 1 err (0w, 1fp)** | **45/83 (54.2%) / 3 err (0w, 3fp)** |
| Home Set B | 50/72 (69.4%) / 2 err (2w, 0fp) | **50/72 (69.4%) / 0 err (0w, 0fp)** | **54/72 (75.0%) / 1 err (0w, 1fp)** |
| Home Pink | 14/25 (56.0%) / 1 err (0w, 1fp) | **14/25 (56.0%) / 0 err (0w, 0fp)** | **14/25 (56.0%) / 1 err (0w, 1fp)** |
| **Grand Home** | **106/180 (58.9%) / 6 err (3w, 3fp)** | **106/180 (58.9%) / 1 err (0w, 1fp)** | **113/180 (62.8%) / 5 err (0w, 5fp)** |
| Away | 44/98 (44.9%) / 30 err (16w, 14fp) | **42/98 (42.9%) / 22 err (12w, 10fp)** | **46/98 (46.9%) / 30 err (14w, 16fp)** |

### 2. Full-Rate 30-fps Clips (Clip 1, Clip 2, Clip 3)

| Clip | Mode | Labelled Recall | Errors (wrong / fp) | Window Coverage (900f) | Teleports (>100 px/f) |
|---|---|---|---|---|---|
| Clip 1 | Baseline | 100/130 (76.9%) | 4 (2w, 2fp) | 70.3% (633) | 15 |
| Clip 1 | Physics only (`interp=0`) | **100/130 (76.9%)** | **2 (1w, 1fp)** | 68.7% (618) | **1** |
| Clip 1 | Physics + `interp=6` | **112/130 (86.2%)** | 5 (1w, 4fp) | **77.8% (700)** | **1** |
| Clip 2 | Baseline | 100/119 (84.0%) | 3 (3w, 0fp) | 70.9% (638) | 16 |
| Clip 2 | Physics only (`interp=0`) | **100/119 (84.0%)** | **2 (2w, 0fp)** | 69.9% (629) | **1** |
| Clip 2 | Physics + `interp=6` | **107/119 (89.9%)** | 3 (2w, 1fp) | **74.4% (670)** | **1** |
| Clip 3 | Baseline | 81/122 (66.4%) | 0 (0w, 0fp) | 55.0% (495) | 8 |
| Clip 3 | Physics only (`interp=0`) | **81/122 (66.4%)** | **0 (0w, 0fp)** | 53.8% (484) | **0** |
| Clip 3 | Physics + `interp=6` | **93/122 (76.2%)** | 3 (1w, 2fp) | **64.8% (583)** | **0** |

## Runtime
Runs in `< 5 ms` per 1,020-frame clip on CPU.
