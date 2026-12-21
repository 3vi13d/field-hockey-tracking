# Cross-Team Tackle ID Swap Investigation (Clips 1 to 3)

## Context

In high school field hockey, the home team wears its dark kit and the away team wears white, while officials and goalkeepers (`REF/GK`) wear a distinct third colour (neon yellow, neon pink, or teal/cyan). Across Clips 1 to 3 on `main` (`67c9b13`), the upper-shirt Lab lightness centroids confirm strong dark-vs-white separation on every clip:

| Clip | Dark Centroid Lab `L` | White Centroid Lab `L` | Separation (`std`) |
|---|---:|---:|---:|
| Clip 1 | 133.3 | 210.4 | 2.403 |
| Clip 2 | 136.8 | 217.3 | 2.464 |
| Clip 3 | 140.2 | 240.2 | 2.794 |

On `main` (`67c9b13`), `src/swap_review.py` reported 39 total ID switches across Clips 1 to 3 (2,523 GT boxes, IoU 0.5), with 23 / 39 (59.0%) tagged `cross_team_crossing`, 14 / 39 (35.9%) `same_team_crossing`, and 2 / 39 (5.1%) `frame_edge_exit_reentry`.

## Controlled Experiments (Sequential CPU, Clips 1 to 3)

We tested nine distinct mechanisms targeting both online BoT-SORT association and offline kit splitting / tracklet stitching / gap interpolation. Every full-pipeline run was executed sequentially on CPU using the cached raw detections (`--dets_in`) through `pitch_mask.py -> adaptive_kit_v3.py -> stitch_tracks.py --cluster_stitch --appearance`.

| Experiment | Mechanism | Matched (/2,523) | Full Swaps | Held-Out Swaps (k=100..149) | Weighted Dom. Cov. | Cross-Team Collisions | Outcome |
|---|---|---:|---:|---:|---:|---:|---|
| **Baseline (`main` `67c9b13`)** | Pure-IoU BoT-SORT + `adaptive_kit_v3` (`team_split_run=25`) + `stitch_tracks` | **2,423** | **39** | **8** | **85.0%** | **4** | Baseline |
| 1. Online Lab `L` penalty | Penalize `get_dists` when `|L_track - L_det| >= 35..50` | raw 2,372..2,390 | raw 57..92 (vs 50) | - | - | raw 7..9 (vs 8) | Regressed |
| 2. Contention-only Lab `L` penalty | Apply kit-L penalty only when >= 2 candidates compete (`kw=0.3/0.5`) -> full pipeline | 2,425 / 2,424 | 48 / 48 | 10 / 12 | 85.7% / 85.6% | 4 / 7 | Regressed (Clip 1 `90.6% / cc 0`, Clip 3 `15 -> 23`) |
| 3. Shirt-crop tie-breaker (capped `<= 0.79`) | Contention-only upper-shirt Lab `L` tie-breaker below `match_thresh` | raw 2,389..2,390 | raw 53..60 (vs 50) | - | - | raw 8..11 (vs 8) | Regressed |
| 4. 2-cluster Dark/White hard gate | Clip-calibrated 2-means margin `>= 0.55` hard gate in BoT-SORT -> full pipeline | 2,424 | 41 | 9 | 85.1% | 6 | Slight regression (raw `50 -> 49`, stitched `39 -> 41`) |
| 5. Shorter `adaptive_kit_v3` splits | `smooth_win=5`, `team_split_run=10 / 6` | 2,424 / 2,424 | 45 / 49 | 10 / 12 | 83.3% / 83.2% | 5 / 5 | Regressed (over-splits shadows/occlusions) |
| 6. Longer / disabled `A <-> B` splits | `team_split_run=45 / 9999` | 2,423 / 2,423 | 39 / 42 | 7 / 9 | 85.0% / 79.6% | 4 / 7 | Flat at 45; regressed when disabled |
| 7. Trim or drop interpolated boxes | `interp_max_gap=0..25` or drop interpolated boxes overlapping opposite-team real boxes (`IoU >= 0.4..0.6`) | 2,389..2,423 | 39..45 | 7..11 | 83.8%..85.0% | 4..7 | Regressed or flat (`interp_max_gap=20..35` optimal) |
| 8. Same-team scramble clusters only | `stitch_tracks --cluster_stitch --same_team_clusters` | 2,423 | 39 | 7 | **86.0%** (+1.0%) | 5 | Higher coverage, swaps flat, `cc +1` |
| 9. No scramble-cluster splitting | `stitch_tracks --appearance` (no `--cluster_stitch`) | 2,420 | 39 | 8 | **86.8%** (+1.8%) | 4 | Higher coverage, swaps flat, matched `-3` |

*(Note: in Experiment 6/8, held-out slice `k=100..149` with exclusive `k_hi=149` vs `k_hi=150` differs by 1 swap on Clip 3; all baseline comparisons in the PR table use the standard 50-frame held-out slice `k=100..149` inclusive, i.e. `k_lo=100, k_hi=150`, where baseline is 8.)*

## Root-Cause Findings

None of the nine tracker-side changes cleared the `<= 25` swaps acceptance bar, so default tracking behaviour on `main` is intentionally left unchanged. Frame-by-frame inspection of all 39 switches revealed why:

1. **Unlabeled-opponent pass-by ambiguity in partial-GT evaluation (`eval_ambig_opp_passby`):**
   In 4 switch events (forming 4 `A -> B -> A` ping-pong pairs, i.e. 8 reported swaps across Clips 1 and 3), the previous track `frm` is **still on the GT player box at `IoU >= 0.50`** on the switch frame while an opposite-team track (often an interpolated occlusion bridge) briefly has slightly higher IoU with the GT box (for example, Clip 1 P6 frame 330: `0.88` vs `0.83`; Clip 3 P6 frame 246: `0.78` vs `0.72`; Clip 3 P1 frame 336: `0.65` vs `0.59`). Because `eval_tracks.py` matches 6 labeled players against all 22 on-field tracks by pure IoU without team awareness, it reports 2 swaps and 1 cross-team collision even when both tracks stayed on their true players.
2. **Overlapping bounding-box crops during tackles defeat per-box kit penalties in online BoT-SORT:**
   During the exact frames of a 2-player tackle, a foreground player's bounding box contains pixels of the background player (and vice versa). Injecting per-box kit lightness or 2-cluster penalties into BoT-SORT's online distance matrix consistently breaks or swaps more tracks than pure IoU (mirroring the PR #10 finding for online OSNet ReID).
3. **Genuine remaining swaps are split across three distinct causes:**
   - Short detector occlusion dropouts during close crossings (e.g. Clip 3 P1 frames 336 and 552),
   - Same-team crossing swaps inside `stitch_tracks` (e.g. Clip 2 P4/P5 frames 324 to 366: 4 swaps between two Team B tracks),
   - Occasional early/late cut boundaries in `adaptive_kit_v3.py` when a track genuinely switches teams mid-track (e.g. Clip 2 P1 frame 274).

## Diagnostic Upgrade in This PR

`src/swap_review.py` now reports three additional per-event and summary fields without altering `eval_tracks.py` or any tracking defaults:
- `frm_iou_at_wf`: IoU between the previous track `frm` and the GT box on the switch frame,
- `to_interpolated`: whether the newly matched box on the switch frame is interpolated,
- `eval_ambig_opp_passby`: `True` when `frm_iou_at_wf >= thr` and `frm_team != to_team` (unlabeled-opponent pass-by ambiguity).

Across Clips 1 to 3 on `main` (`67c9b13`), `swap_review.py` runs in `307.9 ms` total and reports:
- Total swaps: `39` (`cross_team_crossing`: 23, `same_team_crossing`: 14, `frame_edge_exit_reentry`: 2, `gap_fragmentation`: 0)
- `eval_ambig_passby_swaps`: `4` (Clip 1: 1, Clip 2: 0, Clip 3: 3), accounting for 8 ping-pong swaps
- `interpolated_target_swaps`: `5` (Clip 1: 1, Clip 2: 1, Clip 3: 3)

## Recommended Next Steps

1. **Pose-keypoint or foreground-segmentation torso crops** (rather than rectangular bounding-box crops) if we revisit tackle-time kit separation, so overlapping opponent pixels do not corrupt kit colour during crossings.
2. **Boundary refinement in `adaptive_kit_v3.py`** using overlap-frame localization to snap mid-track `A <-> B` split points to the exact crossing frame instead of the smoothed-window transition frame.
3. **Optional team-aware reporting alongside standard `eval_tracks.py`** (or denser multi-player GT on crossing windows) so unlabeled-opponent pass-bys are tracked separately from genuine tracker ID switches.
