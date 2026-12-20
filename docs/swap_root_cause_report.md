# Swap Root-Cause Report and New-Kit REF/GK Generalisation Harness

## 1. Remaining ID-Swap Root-Cause Breakdown (Post PR #10)

`src/swap_review.py` inspects every remaining ID switch across Clips 1 to 3 (`39` total swaps after PR #10, down from `60` on the initial full-frame baseline and `50` on PR #8).

| Category | Clip 1 (13) | Clip 2 (11) | Clip 3 (15) | Total (39) | Share |
|---|---|---|---|---|---|
| `cross_team_crossing` | 4 | 7 | 12 | **23** | **59.0%** |
| `same_team_crossing` | 7 | 4 | 3 | **14** | **35.9%** |
| `frame_edge_exit_reentry` | 2 | 0 | 0 | **2** | **5.1%** |
| `concurrent_handoff` | 0 | 0 | 0 | **0** | **0.0%** |
| `gap_fragmentation` | 0 | 0 | 0 | **0** | **0.0%** |
| *Subset: explicit team flips (`frm_team != to_team`)* | *4* | *5* | *10* | ***19*** | ***48.7%*** |
| *Subset: concurrent (`frm` and `to` coexist)* | *13* | *9* | *15* | ***37*** | ***94.9%*** |
| *Subset: short ping-pongs (`A -> B -> A` <= 5 label frames)* | *4* | *4* | *10* | ***18*** | ***46.2%*** |

### Key Takeaways and Single Highest-ROI Next Fix
1. **Gap fragmentation is solved (`0 / 39`):** PR #8 and PR #10 eliminated dropout-driven fragmentation on labelled players. `94.9%` of all remaining swaps happen while both tracks are simultaneously alive on screen.
2. **Short cross-team duel ping-pongs dominate (`59.0%` cross-team crossings; `46.2%` short `A -> B -> A` ping-pongs):** during a tight tackle or crossing between opposing players, BoT-SORT briefly swaps or merges the two tracks for 2 to 15 frames (too short for `adaptive_kit_v3`'s `--team_split_run 25`), causing a 2-swap `A -> B -> A` bounce.
3. **Highest-ROI next fix:** add a lightweight **kit-colour penalty to BoT-SORT association** (or a short-window cross-team overlap resolver in `stitch_tracks.py`) so tracks with opposing kit colours cannot swap identities during a 2 to 15 frame overlap. That single mechanism targets `23 / 39 (59.0%)` of all remaining swaps.

## 2. New-Kit and REF/GK Generalisation Harness (`src/eval_kit_generalisation.py`)

`src/eval_kit_generalisation.py` evaluates unsupervised kit assignment and `REF/GK` classification on either a lightweight **1-fps labelled JSON** (~150 boxes on a 30 s clip) or the existing 5-fps player benchmark format. It automatically finds the optimal bijection between unsupervised outfield cluster labels (`A` / `B`) and ground-truth team names, while evaluating `REF/GK` directly.

### Baseline on Clips 1 to 3 (PR #10 Tracks, Outfield Players)

| Clip | Matched / GT | Team accuracy | Outfield accuracy | REF/GK FP on outfield | Cross-team collisions | Runtime |
|---|---|---|---|---|---|---|
| Clip 1 | 803 / 821 | **99.63%** | 99.63% | 0 | 1 | 31.6 ms |
| Clip 2 | 850 / 900 | **97.29%** | 97.29% | 0 | 1 | 27.1 ms |
| Clip 3 | 770 / 802 | **99.35%** | 99.35% | 0 | 2 | 32.5 ms |

### Lightweight 1-fps Tagging Format (for a New Kit-Colour Clip)

To stress-test `adaptive_kit_v3.py` on a game with non-blue/white kits (for example red vs black, navy vs green, or a team wearing yellow or teal near the official/GK priors), create a JSON file with one entry per second (30 frames at 1 fps, ~5 to 10 boxes per frame = ~150+ boxes):

```json
{
  "frames": [
    {
      "win_frame": 60,
      "boxes": [
        {"bbox": [412.0, 310.0, 448.0, 405.0], "label": "Red"},
        {"bbox": [780.0, 290.0, 815.0, 382.0], "label": "Black"},
        {"bbox": [1120.0, 240.0, 1150.0, 325.0], "label": "REF/GK"}
      ]
    }
  ]
}
```

Valid `REF/GK` label aliases: `"REF/GK"`, `"REF"`, `"GK"`, `"other"`, `"official"`, `"umpire"`, `"goalkeeper"`.
Recommended acceptance bar on a new kit-colour clip:
- Box-weighted team accuracy `>= 97.0%`
- `REF/GK` precision `>= 0.90` and recall `>= 0.80`
- Cross-team collisions `<= 2`

## Runtime (8-core Intel Xeon CPU, sequential)

- `src/swap_review.py`: Clip 1 `94.6 ms`, Clip 2 `116.2 ms`, Clip 3 `114.7 ms` (total `325.5 ms`).
- `src/eval_kit_generalisation.py`: Clip 1 `31.6 ms`, Clip 2 `27.1 ms`, Clip 3 `32.5 ms` (total `91.2 ms`).
- Zero impact on default pipeline runtime.
