# Ball Interpolation and Pass Event Tagging

**Audience**: This document is intended for computer vision and machine learning engineers evaluating ball tracking post-processing and downstream event tagging pipelines. Readers should be familiar with object detection confidence metrics, multi-object tracking data structures, and spatial filtering techniques. Readers looking for general pipeline architecture or deployment workflows should consult the main repository documentation.

**Status**: Experimental prototype. Short-gap interpolation is effective, but event tagging is left open and not merged pending improvements to possession handling in crowded groups.

## Method

The pipeline consists of two stages: trajectory post-processing in `src/ball_postprocess.py` and rule-based event tagging in `src/pass_events.py`.

### Ball Track Post-Processing (`src/ball_postprocess.py`)

The script accepts an existing per-frame ball track and applies a two-step temporal filter:

1. **Step 1: Spike Rejection**: Outlier detections that jump away from an otherwise smooth trajectory are pruned. A detection is flagged as a spike if its perpendicular deviation exceeds `--spike_dev` px (default `60`) from the straight line connecting its nearest detected temporal neighbours on both sides (each within `--spike_win` samples, default `12`). To prevent pruning valid rapid movement, this rejection only triggers if the two neighbouring detections are closer to each other in Euclidean distance than the measured deviation. Pruned spikes are set to empty positions unless `--spike_replace` is supplied. Spike rejection can be disabled with `--no_spike`.
2. **Step 2: Short-Gap Interpolation**: Missing sample runs of at most `--max_gap` consecutive frames (default `5` at 30 fps; set to `1` for 5 fps inputs) bounded by valid detections are linearly interpolated. Interpolation is permitted only when the implied velocity is at most `--max_speed` px per frame (default `30`) and both bounding anchor detections have confidence scores of at least `--min_anchor_conf` (default `0.45`).

Input formats supported:
* JSON object: `{"frames": [{"frame": int, "ball": [x, y], "conf": float}]}`
* JSON object: `{"dets": [[frame, x, y, conf], ...]}` (requires `--conf`, default `0.25`, and `--n_frames`)
* NumPy `.npy` array of shape `(N, 4)` containing rows of `[frame, x, y, conf]`

The output JSON contains the processed `"frames"` list and a `"postprocess"` dictionary logging the parameters applied.

### Pass and Possession Event Tagging (`src/pass_events.py`)

`src/pass_events.py` processes the post-processed ball track along with team-labelled player tracks (`{"frames": [{"win_frame": int, "tracks": [{"track_id": int, "bbox": [x1, y1, x2, y2], "team": str}]}]}`).

* **Possession Criteria**: A player is considered in possession if the ball coordinates fall within `--radius` (default `0.6`) bounding box heights of the player's feet (bottom center of bbox), and the ball is not positioned above `--upper_frac` (default `0.5`) of the box height. A hysteresis buffer of `--margin` (default `0.15`) prevents rapid oscillation at the boundary. Non-player detections (officials or goalkeepers labelled `"other"`) are excluded unless `--keep_other` is set.
* **Temporal Smoothing**: Raw frame-level possession assignments are smoothed with a rolling window of `--smooth` (default `3`), requiring a minimum dwell of `--min_dwell` (default `4`) frames, and bridging gaps up to `--bridge` (default `6`) frames.
* **Event Construction**: When consecutive possession segments belong to different player tracks and the gap between them does not exceed `--max_gap` (default `45`) frames, an event is generated:
  * Same team: `"pass"`
  * Different teams: `"turnover"`
  * Involving `"other"`: `"other_touch"`
* **Event Filtering**: Events can be filtered by minimum ball travel distance via `--min_dist` (default `0.0`, measured in player bounding box heights) and maximum bounding box intersection-over-union via `--max_overlap` (default `1.0` IoU). Frame rate defaults to `--fps 29.97`.

The output JSON structure contains `"params"`, `"possessions"`, and `"events"`.

## CLI Usage

```bash
python src/ball_postprocess.py --inp outputs/ball_track.json --out outputs/ball_track_pp.json
python src/ball_postprocess.py --inp outputs/ball_track_5fps.json --out outputs/ball_track_5fps_pp.json --max_gap 1
python src/pass_events.py --ball outputs/ball_track_pp.json --tracks outputs/tracks_stitched.json --out outputs/events.json
```

## Results

Evaluation metric: A hit requires the predicted ball center to be within 15 px of the ground truth label. Errors denote either a prediction further than 15 px from the label or a detection generated on a frame where the ball is labelled not visible.

### Held-Out Sets (5 fps)

Evaluated with `--max_gap 1`:

| Set | Before | After |
| :--- | :--- | :--- |
| Home Set A | 106/180 hits, 6 errors | 110/180 hits, 5 errors |
| Home Set B | 14/25 hits, 1 error | 14/25 hits, 1 error |
| Away Set | 22/49 hits, 15 errors | 24/49 hits, 13 errors |

### 30-Second Clips (30 fps)

Evaluated across frames 60 to 58 before the end:

| Clip | Before | After |
| :--- | :--- | :--- |
| Clip 1 | 100/130 hits, 4 errors, coverage 633/900 (70.3%) | 107/130 hits, 3 errors, coverage 651/900 (72.3%) |
| Clip 2 | 100/119 hits, 3 errors, coverage 640/902 (71.0%) | 101/119 hits, 3 errors, coverage 645/902 (71.5%) |
| Clip 3 | 81/122 hits, 0 errors, coverage 495/902 (54.9%) | 82/122 hits, 1 error, coverage 512/902 (56.8%) |

*Clip 3 note*: The single added error is an interpolated position on a frame labelled as not visible. On inspection the ball appears to be on the turf among the players' sticks in that frame, so the label may be wrong, but it is counted as an error.

### Experiment note: optional off-pitch (scoreboard) rejection

Testing was conducted by discarding ball detections falling outside the per-frame green-turf pitch mask (generated from `src/pitch_mask.py`, without upward vertical extension) prior to post-processing.
* Eliminated 11 false detections caused by the scoreboard graphic on Clip 1.
* Clip 2 and Clip 3 had zero off-pitch false detections.
* Clip 1 before post-processing shifted from 100/130 hits (4 errors) to 100/130 hits (3 errors).
* Clip 1 after post-processing shifted from 107/130 hits (3 errors) to 107/130 hits (2 errors).
* No labelled hits were lost across any clip.

This is an experiment note only: the mask step is not included in the code of this change. It removed scoreboard false detections without losing labelled hits, but it did not change any Clip 1 event, so it does not fix the event tagger.

## Pass and Turnover Event Verification

Events generated on post-processed ball tracks paired with default stitched player tracks:

| Clip | Possessions | Passes | Turnovers | Events on the unprocessed ball track |
| :--- | :--- | :--- | :--- | :--- |
| Clip 1 | 23 | 5 | 5 | 8 (4 passes, 4 turnovers) |
| Clip 2 | 21 | 2 | 9 | 10 (2 passes, 8 turnovers) |
| Clip 3 | 25 | 2 | 10 | 10 (2 passes, 8 turnovers) |

### Visual Check of Clip 1 Events

A frame-by-frame inspection of start, middle, and end frames across the 10 detected Clip 1 events showed:
* **Genuine (2/10)**: One clean cross-field pass and one turnover where possession transferred between opposing players during a tackle.
* **Dubious (1/10)**: A possible short pass in a contested group, but the assigned passer was not the individual closest to the ball.
* **False Positives (7/10)**: Caused by possession bouncing between players in close proximity to a slow or stationary ball, track ID swaps between nearby teammates, or a stationary ball sitting near the sideline. 6 of the 10 detected events exhibited total ball travel under 0.3 player box heights.

Most false events stem from near-instantaneous handoffs between adjacent players rather than spurious ball detections. Pruning the scoreboard detections left the Clip 1 event list unchanged. Additionally, on Clip 2, two turnover events spanned sudden ball coordinate shifts of several hundred pixels between frames, likely false ball detections or a camera cut.

Setting `--min_dist 0.3` reduces Clip 1 events to 4, but the stationary sideline artifact remains present. Spatial displacement filtering alone is insufficient to clean the event output.

## Performance

Runtime benchmarks measured on CPU:
* **`src/ball_postprocess.py`**: about 0.9 ms per 30 s clip.
* **`src/pass_events.py`**: about 10 to 12 ms per 30 s clip.

Neither stage adds noticeable overhead to primary detection and player tracking execution paths.

## Limitations

* **Proximity Handoffs**: When multiple players contest a ball or stand in close proximity, small shifts in ball-to-foot distance trigger false turnover and pass events even if the ball is unplayed.
* **Identity Switches**: Tracking ID fragmentation or swaps between teammates directly manifest as false pass events.
* **Rapid Ball Teleportation**: Large tracking jumps between unrelated detections (such as background false positives) are not currently rejected by the event parser, leading to impossible passes or turnovers across the field.
* **Straight-Line Assumption**: Linear interpolation across gaps assumes constant velocity, which fails during abrupt trajectory bounces or high-arc aerial passes.

## Conclusion

Short-gap interpolation improves or preserves labelled ball recall on the held-out sets and all three clips. Errors fall on the held-out sets and Clip 1, stay level on Clip 2, and rise by one on Clip 3. However, the rule-based event tagger is not reliable: only 2 of the 10 Clip 1 events looked genuine on visual inspection. PR #5 is therefore left open and not merged, for two reasons: the pass/turnover tagger does not yet produce clean, visually verified events on Clip 1, and Clip 3 gains one labelled error. It can be reconsidered once possession assignment handles crowded groups and track ID handoffs.

## Follow-up: scoreboard persistence filter, exclusion polygon and carrier-coupled interpolation

Three optional steps were added to `src/ball_postprocess.py`. All are disabled by default, leaving default outputs identical to earlier runs across all three clips.

### CLI Usage for Follow-up Features

```bash
python src/ball_postprocess.py --inp outputs/ball_track.json --out outputs/ball_track_pp.json --persist
python src/ball_postprocess.py --inp outputs/ball_track.json --out outputs/ball_track_pp.json --exclude_poly configs/scoreboard_polygon.json
python src/ball_postprocess.py --inp outputs/ball_track.json --out outputs/ball_track_pp.json --carrier_tracks outputs/tracks_stitched.json
```

### Static Persistence Filter (`--persist`)

Detections are grouped into chains when consecutive points arrive within `--persist_link` samples (default `2`) and `--persist_px` px (default `2`) of the chain anchor. Chains spanning at least `--persist_frames` frames (default `10`) with at least `--persist_min_dets` detections (default `3`) are pruned.

| Set | Post-processed baseline | With `--persist` |
| :--- | :--- | :--- |
| Home Set A (5 fps) | 110/180 hits, 5 errors | 93/180 hits, 5 errors |
| Home Set B (5 fps) | 14/25 hits, 1 error | 14/25 hits, 1 error |
| Away Set (5 fps) | 24/49 hits, 13 errors | 24/49 hits, 13 errors |
| Clip 1 (30 fps) | 107/130 hits, 3 errors, 72.3% cov | 99/130 hits, 3 errors, 66.9% cov (49 dropped) |
| Clip 2 (30 fps) | 101/119 hits, 3 errors, 71.5% cov | 99/119 hits, 3 errors, 69.7% cov (11 dropped) |
| Clip 3 (30 fps) | 82/122 hits, 1 error, 56.8% cov | 82/122 hits, 1 error, 56.8% cov (0 dropped) |

The filter missed the Clip 1 scoreboard false detections entirely. The 16 scoreboard detections split across an isolated 7-frame run (frames 937 to 943), a drifting run of 33 px across frames 117 to 124, and single-frame detections. None met the 10-frame threshold. Lowering `--persist_frames` to `7` dropped the scoreboard run and lowered Clip 1 errors to 2, but dropped 103 valid detections and cut hits to 91/130 (61.7% coverage). Setting `--persist_min_dets 2` on 5 fps inputs dropped Home Set A to 85/180. Slow-moving or stationary balls during dribbles and restarts trigger the filter, leading to unwanted drops.

### Static Exclusion Polygon (`--exclude_poly`)

Broadcast-specific areas can be masked out using JSON coordinate bounds (for example, `{"polygons": [[[60, 350], [160, 350], [160, 420], [60, 420]]]}`).

| Clip | Post-processed baseline | With `--exclude_poly` |
| :--- | :--- | :--- |
| Clip 1 | 107/130 hits, 3 errors, 72.3% cov | 107/130 hits, 1 error, 70.8% cov |
| Clip 2 | 101/119 hits, 3 errors, 71.5% cov | 101/119 hits, 3 errors, 71.5% cov (unchanged) |
| Clip 3 | 82/122 hits, 1 error, 56.8% cov | 82/122 hits, 1 error, 56.8% cov (unchanged) |

A tailored polygon removed all 16 scoreboard detections on Clip 1 with no labelled hit lost, removing 2 of the 3 errors.

### Carrier-Coupled Dribble Interpolation (`--carrier_tracks`)

When filling gaps up to `--carrier_max_gap` frames (default `5`), if both bounding frames find the ball within `--carrier_radius` box heights (default `0.6`) of the feet of the same player track, positions are shifted via `--carrier_blend` (default `1.0`) toward the foot position plus the interpolated ball-to-foot offset.

| Clip | Post-processed baseline | With `--carrier_tracks` | Moved frames |
| :--- | :--- | :--- | :--- |
| Clip 1 | 107/130 hits, 3 errors | 107/130 hits, 3 errors | 17 filled frames moved (5 labelled) |
| Clip 2 | 101/119 hits, 3 errors | 101/119 hits, 3 errors | 2 filled frames moved (0 labelled) |
| Clip 3 | 82/122 hits, 1 error | 82/122 hits, 1 error | 10 filled frames moved (1 labelled) |

Hit and error metrics remained unchanged across all clips. On the 6 labelled frames that shifted, the ground truth error distances moved from 0.7 to 4.4, 3.7 to 4.4, 4.2 to 2.7, 1.7 to 3.3, 1.7 to 2.9 px (Clip 1) and 0.1 to 3.4 px (Clip 3). All stayed inside the 15 px hit limit, but mean distance on those frames rose from 2.0 px linear to 3.5 px coupled. Varying `--carrier_radius` (`0.8`, `1.0`) or setting `--carrier_blend 0.5` produced identical hit/error counts.

Downstream event counts shifted minimally: Clip 1 remained at 10 (9 with `--persist`, 10 with `--exclude_poly`), Clip 2 went from 11 to 10 with carrier coupling, and Clip 3 remained at 12. These events were not re-checked visually; the earlier visual check found only 2 of the 10 Clip 1 events genuine.

### Runtime

Benchmarked on CPU for Clip 1:
* Baseline post-processing: 0.9 ms
* Post-processing with `--carrier_tracks`: 1.3 ms
* Post-processing with `--persist`: 13 ms

### Conclusion

The persistence filter is not recommended because true balls in low-motion states are pruned and default settings miss the Clip 1 scoreboard cluster. The static exclusion polygon successfully removes the Clip 1 scoreboard cluster without losing labelled hits, but requires per-broadcast configuration. Carrier-coupled interpolation shows neutral overall detection metrics and marginally increased error on the few labelled frames it adjusted. The pull request stays open because pass and turnover event tagging remains noisy.
