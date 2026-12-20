# v5 Player Persistence, Kit / REF-GK Rules, and Off-Pitch Filter

## Summary of Changes
1. **Tighter pitch mask and static boundary-object filter (`src/pitch_mask.py`)**
   - Lowered default upward pitch-mask extension `--margin` from `0.35` (previously run at `0.60`) to `0.20` box heights so trackside objects sitting beyond the far sideline are excluded while far-sideline players and officials remain on-field.
   - Added a general static boundary-object filter (`--static_boundary_turf 0.35`, `--static_boundary_span 25.0`, `--static_boundary_min_len 20`): tracks of at least 20 observations whose median box overlap with the raw unextended turf mask is below 35% and whose total centre displacement across the clip is below 25 px are dropped. Goalkeepers inside the playing area (high turf overlap) and moving officials/players are unaffected.

2. **Upper + lower kit features, domain-accurate REF/GK rules, and general mid-track flip splitting (`src/adaptive_kit_v3.py`)**
   - **Lower-kit inclusion:** Team A vs B voting now combines upper torso Lab features (`y 0.15..0.45`) with lower kit/skirt Lab features (`y 0.50..0.72`, weight `--lower_weight 0.45`), reducing misclassifications caused by bare arms or bright backgrounds on dark-kit players.
   - **Domain-accurate REF/GK rule:** Officials typically wear neon pink or neon yellow, and neither officials nor goalkeepers may wear either outfield team's colour. A track is assigned `other` (`REF/GK`) only when it is far from **both** outfield team centroids in standardised Lab space (`dmin > 0.6 * sep`), has sufficient length (`--other_min_len 8`), and matches neon yellow (`b* > max_team_b + 12`, `sat >= 45`), neon pink/red (`a* > max_team_a + 15`, `sat >= 45`), or teal/cyan goalkeeper (`hue 86..109`, `sat >= 60`, `a* <= 1`, `len >= 10`). This prevents sunlit white or blue outfield players from receiving `REF/GK` labels while reliably catching pink/red and yellow officials.
   - **General mid-track team-flip and REF/GK-flip splitting:** Replaces the REF/GK-only single-cut splitter with a 3-class (`A`, `B`, `other`) smoothed run splitter (`--other_split_run 8`, `--team_split_run 25`, `--team_split_margin 0.35`), cleanly separating mid-track cross-team swaps and official-to-player swaps before stitching.

3. **Internal gap interpolation on stitched tracks (`src/stitch_tracks.py`)**
   - Added `--interp_max_gap` (default `35` frames, `0` to disable): linearly interpolates bounding boxes across internal dropouts of a stitched track ID and marks interpolated entries with `"interpolated": true`, preventing players and officials from blinking off during brief detector dropouts.

## 3-Clip Benchmark (`eval_tracks.py`, IoU 0.5)

Baseline is `main` (`pitch_mask --margin 0.6` + `adaptive_kit_v3` + `stitch_tracks --cluster_stitch --appearance --reid_mode part_hf`).
All runs executed sequentially on an 8-core Intel Xeon CPU.

| Clip | Metric | `main` baseline | PR #8 | Delta |
|---|---|---|---|---|
| Clip 1 | Matched / GT | 798 / 821 | **800 / 821** | +2 |
| Clip 1 | Full swaps / Held-out swaps | 14 / 5 | **14 / 5** | 0 / 0 |
| Clip 1 | Dominant coverage | 72.2% | **75.0%** | +2.8 pp |
| Clip 1 | Cross-team collisions | 3 | **0** | -3 |
| Clip 2 | Matched / GT | 807 / 900 | **844 / 900** | +37 |
| Clip 2 | Full swaps / Held-out swaps | 22 / 3 | **20 / 3** | -2 / 0 |
| Clip 2 | Dominant coverage | 65.8% | **74.1%** | +8.3 pp |
| Clip 2 | Cross-team collisions | 3 | **3** | 0 |
| Clip 3 | Matched / GT | 750 / 802 | **764 / 802** | +14 |
| Clip 3 | Full swaps / Held-out swaps | 19 / 10 | **16 / 6** | -3 / -4 |
| Clip 3 | Dominant coverage | 79.9% | **81.8%** | +1.9 pp |
| Clip 3 | Cross-team collisions | 3 | **2** | -1 |
| **Total** | **Matched / GT** | **2,355 / 2,523** | **2,408 / 2,523** | **+53** |
| **Total** | **Full swaps** | **55** | **50** | **-5** |
| **Total** | **Held-out swaps** | **18** | **14** | **-4** |
| **Total** | **Weighted dominant coverage** | **72.4%** | **76.8%** | **+4.4 pp** |
| **Total** | **Cross-team collisions** | **9** | **5** | **-4** |

## Runtime (8-core Intel Xeon CPU, sequential)
- Clip 1: pitch mask `14.6s`, kit classifier `7.8s`, stitch + ReID `18.3s` (total `40.6s`, vs `49.9s` baseline)
- Clip 2: pitch mask `13.2s`, kit classifier `7.2s`, stitch + ReID `15.0s` (total `35.5s`, vs `42.4s` baseline)
- Clip 3: pitch mask `14.2s`, kit classifier `7.9s`, stitch + ReID `13.4s` (total `35.6s`, vs `43.5s` baseline)
- Total 3-clip post-detection runtime: `111.6s` (down from `135.8s`, no regression).
