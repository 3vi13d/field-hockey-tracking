# Pitch-mask filter and REF/GK labels

Optional steps between tracking and stitching. The default pipeline and its settings are unchanged; these scripts are opt-in.

## Problem

On the benchmark clips the full-frame detector sometimes boxes objects outside the field: houses and the hillside beyond the far side, and a trailer or light tower beyond the far sideline. Those boxes get team labels and appear in the overlay. Separately, officials and goalkeepers were put on one of the two teams, one white-kit player inherited an official's REF/GK label because its track had followed the official earlier, and a colour rule for a pink kit had been tuned on an off-field object.

## Method

1. `src/pitch_mask.py`: per-frame green-turf pitch mask.
   - Turf pixels are HSV hue 30 to 95, saturation >= 40, value >= 30. The mask is closed with a 25 px kernel, the largest connected component is kept, and holes are filled. Because it is recomputed every frame, it follows camera pans and zooms.
   - The region is extended upward by 0.6 times the median box height of that frame, so players on or just beyond the far sideline stay in.
   - A box is on-field if the middle of its bottom edge (the feet) is inside the extended region. A track is off-field if fewer than half its boxes are on-field, and all its boxes are removed; off-field boxes of on-field tracks are removed too.
2. `src/adaptive_kit_v3.py`: kit clustering on the on-field tracks only, so off-field objects do not move the team centroids.
   - REF/GK: a track is REF/GK if it is far from both team centroids and yellow-type, as before. The pink-type rule is removed.
   - Goalkeepers: a track is REF/GK if its shirt is saturated (median saturation >= 60), its median shirt hue is between 86 and 109 (teal or cyan), and its Lab a is <= 1. Blue outfield shirts have hue 107 or more and a clearly positive a; white shirts are unsaturated. This is based on the rule that goalkeepers wear a colour different from all outfield players.
   - Splitting: a track is split only where it switches between REF/GK and a team exactly once, both parts last at least 8 observations, the track is REF/GK as a whole, and the team-side part is close to a team centroid. There is no general team A to team B flip splitting, which lowered kit accuracy on Clip 3 in earlier tests.

Usage:

```bash
python src/pitch_mask.py --tracks outputs/tracks.json --video data/clip1.mp4 --out outputs/tracks_onfield.json --margin 0.6
python src/adaptive_kit_v3.py --tracks outputs/tracks_onfield.json --video data/clip1.mp4 --out outputs/teams.json \
    --out_tracks outputs/tracks_split.json --out_teams_split outputs/teams_split.json
python src/stitch_tracks.py --inp outputs/tracks_split.json --team_json outputs/teams_split.json \
    --out outputs/tracks_stitched.json --min_run 8 --max_gap 60 --gate_max 2.0
```

## Results

Full-frame 1280 px tracks with the offline stitcher (`--min_run 8 --max_gap 60 --gate_max 2.0`). "Previous" is the earlier kit classifier with the outlier bucket; "New" adds the pitch mask and the REF/GK changes. Kit accuracy is the share of matched labelled boxes whose team label is correct; a labelled box labelled REF/GK counts as not correct.

| Clip | Version | Matched boxes | ID swaps | Collisions cross/same | Kit accuracy (matched) |
|---|---|---|---|---|---|
| Clip 1 (821 labelled boxes) | Previous | 798 | 15 | 3/1 | 97.7% |
| Clip 1 | New | 798 | 15 | 3/1 | 97.7% |
| Clip 2 (900 labelled boxes) | Previous | 807 | 24 | 4/2 | 82.2% |
| Clip 2 | New | 807 | 24 | 4/2 | 82.2% |
| Clip 3 (802 labelled boxes) | Previous | 750 | 21 | 3/0 | 93.6% |
| Clip 3 | New | 750 | 21 | 3/0 | 93.6% |

Off-field boxes removed by the pitch mask:

| Clip | Boxes in track file | Boxes removed | Off-field tracks removed | Labelled player boxes removed |
|---|---|---|---|---|
| Clip 1 | 16,482 | 897 | 9 | 0 |
| Clip 2 | 14,385 | 121 | 6 | 0 |
| Clip 3 | 14,635 | 1 | 0 | 0 |

On Clip 1 the removed boxes are on houses, the hillside and a trailer beyond the far sideline. Visual checks on Clip 2 and Clip 3 found only background objects among the removed boxes.

Specific cases on Clip 1, checked in the overlay:
- The goalkeeper in the dark padded kit, previously labelled as the darker team, is now REF/GK. Two other tracks of goalkeepers in the same kit are also REF/GK, and the light cyan goalkeeper on Clip 3 is now REF/GK.
- The white-kit player whose track had followed the yellow official is now on the lighter team. Its track is split at the switch (frame 54).
- The yellow officials are still REF/GK.
- Not fixed: one trailer or light tower beyond the far sideline is still detected. Its foot point is only about 0.3 box heights above the top of the turf, similar to labelled players near the far sideline (up to 0.27), so a tighter margin would risk dropping real players. After the pink rule was removed, two short tracks on trailers beyond the sideline are labelled as a team instead of REF/GK.

The pitch mask takes about 20 s per 30 s clip on CPU; the kit classifier takes about 6 s.

## Decision

Tracking scores and kit accuracy are unchanged on all three clips, and no labelled player box is removed. The change removes off-field boxes and fixes the goalkeeper and white-player labels on Clip 1, but it does not improve the benchmark numbers, and one off-field object remains.
