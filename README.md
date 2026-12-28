# Field hockey broadcast tracking

Ball and player tracking for broadcast field hockey video: player detection, multi-object tracking, automatic team assignment from kit colour, offline tracklet stitching, evaluation against labelled players, and a combined overlay renderer.

## Filming setup

The games are filmed from the roof of a commentary box overlooking American football fields. These are multi-use turf fields that also carry American football markings, and the camera gives an elevated sideline broadcast perspective that pans and zooms to follow play.

## Pipeline

1. **Detect and track** (`src/track_players.py`): a player detector runs on the full frame at 1280 px, and Ultralytics BoT-SORT links the detections into tracks at the full frame rate.
2. **Assign teams** (`src/adaptive_kit.py`): a zero-ground-truth classifier. It masks out green turf pixels in each box, takes the median Lab colour of the shirt region (upper torso), aggregates per track, and clusters tracks into two teams with k-means (k=2). Team A is the darker kit, Team B the lighter kit.
3. **Stitch tracklets** (`src/stitch_tracks.py`): an offline pass that estimates camera pan from the median motion of tracked boxes, splits tracks where the team label flips for a sustained run, and links tracklets of the same team across gaps using pan-compensated, box-height-normalised motion with a gate that grows with the gap.
4. **Evaluate** (`src/eval_tracks.py`): matches tracker boxes to labelled player boxes (Hungarian assignment, IoU >= 0.5) and reports matched boxes, ID swaps, dominant-ID share, and cross-team and same-team ID collisions.
5. **Render** (`src/render_overlay.py`): draws player boxes coloured by team, track IDs, and the ball with a short trail.

## Key engineering findings

- **Tiling caused seam ID swaps.** The baseline detector split each 1920x1080 frame into 640 px tiles with no overlap. Players standing on a tile boundary (x=640 or x=1280) were cut into half-body boxes. About 24 of 40 full-rate ID transitions involved a box cut at a tile seam or the image border, and because the old ID often continued on a neighbouring or half box while a new ID took the player, these handoffs overlap in time and cannot be repaired by sequential stitching.
- **Overlapping tiles helped but were slow.** 160 px overlapping tiles with a border-clip filter removed most seam cuts, at the cost of more detector passes per frame.
- **Full-frame 1280 removed the seams and ran faster.** Running the same player detector once on the whole frame at 1280 px avoids tile seams entirely. On Clip 1 detection took 111.5 s against about 275 s for the non-overlapping tiled baseline and 356 s for 160 px overlapping tiles (CPU, 8 cores). On Clip 3 the figures were 109.7 s, 294.5 s and 351.4 s.
- **Zero-ground-truth kit clustering generalised.** A kit-colour rule tuned on one game failed on another game with different kits. Clustering shirt colours per game, with no labels, gave usable team labels on all three clips and let the stitcher refuse links between teams.
- **Camera-pan offline stitching recovered identities across short gaps.** Compensating for camera pan before comparing positions improved stitching; without it the stitcher produced a same-team collision on the development clip. Keeping the maximum gap at 60 frames (2 s) avoided merging different teammates across long gaps.
- **Generic street-clothes ReID underperformed.** OSNet embeddings trained on pedestrian data did not reduce ID swaps: BoT-SORT, Deep OC-SORT and StrongSORT with OSNet scored 33, 33 and 38 swaps on Clip 1, against 33 for plain BoT-SORT without ReID, and ran far slower. Field hockey players on the same team look alike at broadcast resolution, so appearance from a generic model adds little.

## Benchmark on three broadcast clips

Each clip is a 30 s window labelled at 5 fps for 6 players (3 per team). Scores come from `eval_tracks.py` at IoU >= 0.5. Each cell shows matched boxes, ID swaps, and cross-team/same-team collisions.

| Variant | Clip 1 (821 boxes) | Clip 2 (900 boxes) | Clip 3 (802 boxes) | Total swaps |
|---|---|---|---|---|
| Baseline: 640 px tiles, no overlap + BoT-SORT | 818, 33, 4/0 | 847, 55, 5/0 | 732, 66, 4/0 | 154 |
| 160 px overlapping tiles + adaptive stitcher | 806, 13, 2/0 | 852, 27, 2/0 | 746, 49, 4/0 | 89 |
| Full-frame 1280 + BoT-SORT | 798, 19, 3/0 | 807, 29, 2/2 | 750, 26, 3/0 | 74 |
| Full-frame 1280 + BoT-SORT + adaptive stitcher | 798, 15, 3/1 | 807, 24, 4/2 | 750, 21, 3/0 | 60 |

Full-frame 1280 matches slightly fewer labelled boxes on Clip 1 and Clip 2. Some labelled boxes were themselves cut at a tile seam, because the labelling prefill came from the tiled detector, so a full-body detection there can fall below IoU 0.5 against the half-body label. Full-frame 1280 also misses a few small distant players.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Detect and track players (full frame, 1280 px)
python src/track_players.py --video data/clip1.mp4 --model models/player_detector.pt --out outputs/tracks.json

# 2. Assign teams from kit colour (no labels needed)
python src/adaptive_kit.py --tracks outputs/tracks.json --video data/clip1.mp4 --out outputs/teams.json

# 3. Stitch tracklets (settings used for the benchmark)
python src/stitch_tracks.py --inp outputs/tracks.json --team_json outputs/teams.json \
    --out outputs/tracks_stitched.json --min_run 8 --max_gap 60 --gate_max 2.0

# 4. Evaluate against labelled players (optional)
python src/eval_tracks.py outputs/tracks_stitched.json --gt data/clip1_labels.json

# 5. Render the overlay (ball detections optional)
python src/render_overlay.py --video data/clip1.mp4 --tracks outputs/tracks_stitched.json \
    --out outputs/overlay.mp4 --title "Clip 1"
```

If `--model` is omitted, `track_players.py` uses the COCO `person` class of a stock YOLO model, which is weaker on distant players. The benchmark used a player detector fine-tuned on broadcast field hockey; model weights are not included in this repository, and neither are videos or labels. Rendering needs `ffmpeg` on the PATH.

Stitch settings `--min_run 8 --max_gap 60 --gate_max 2.0` were chosen on Clip 1, so treat them as mildly tuned.

## Broadcast stats from the scoreboard and commentary (optional)

`src/run_broadcast_stats.py` reads the on-screen scorebug with local OCR and the commentary audio with local speech-to-text, then lines the two up to produce goal times, confirmed score changes, probable scorers and basic match rates. Everything runs on the CPU of the local machine.

```bash
# Optional dependencies, only needed for broadcast stats
pip install rapidocr-onnxruntime faster-whisper
# ffmpeg must be on the PATH for audio extraction

python src/run_broadcast_stats.py data/broadcast_clip_a.mp4 --out outputs/broadcast_clip_a_events.json
```

- `src/scoreboard_ocr.py` samples the scorebug every 2 s, parses team codes, scores, period and clock, and debounces single-sample misreads. Clips with no scorebug report `scoreboard_present: false`.
- `src/commentary_events.py` extracts the audio with `ffmpeg`, skips clips with no audio stream or a silent track, transcribes with `faster-whisper` (`base.en` by default), and extracts goals, shots, saves, penalty corners and cards. Clock readings such as "7-18 left" are not treated as spoken scores, and repeated goal calls or spoken scores are merged.
- Scoreboard goals are matched with commentary in a time window. Shot, save and penalty-corner rates stay empty unless confirmed counts are supplied with `--counts`.

These packages are not in `requirements.txt`, so the tracking pipeline and its tests install and run without them. The speech model is downloaded once on first use and cached locally; pass `--model-dir` to choose the cache directory.

## Hybrid vision-triage queue sorter (optional)

`src/hybrid_triage_sort.py` reorders a labelling pack so likely balls are reviewed first and likely empty frames last. Match tracking itself stays fully local: cloud vision models are used only on the small set of hard frames mined for human labelling, and 0% of those frames are auto-deleted. Task A candidate crops default to Claude Sonnet 5.6; Task B hard-miss tiles default to GPT-6.3 Astra. See `docs/hybrid_vision_triage.md` and the pipeline infographic in `docs/`.

```bash
# Optional dependency, only needed for live API calls
pip install requests

python src/hybrid_triage_sort.py /path/to/pack --video clip.mp4 --task task_b --dry-run --max-usd 1.00
```

`--dry-run` builds 3-frame panels and estimates cost with no API calls. A live run requires `--max-usd`. Original pack files are never modified.

## Jersey naming, labelling and QA (optional)

After tracking, `src/name_tracks.py` splits mixed-identity tracks, confirms two-digit and clean single-digit jersey reads, carries a name across a short break, and rejoins jump cuts that camera-pan compensation shows were not player motion. A name is drawn at most once per frame. Single-digit confirmation refuses a lone digit when the same piece also produced a two-digit read containing that digit (for example `14` read as `4`).

```bash
python src/name_tracks.py --tracks outputs/tracks_stitched.json --reads outputs/jersey_reads.json \
    --roster roster.json --kit outputs/kit_scores.json --out outputs/named_tracks.json
```

`tools/label_tool/serve.py` is a local labelling page for segment and ball items. Paths, frame size and the team label are CLI arguments.

```bash
python tools/label_tool/serve.py --extract --video data/clip_q1.mp4 \
    --segments data/segments.json --ball-frames data/ball_frames.json --tracks outputs/tracks_stitched.json
python tools/label_tool/serve.py --segments data/segments.json --ball-frames data/ball_frames.json
```

`src/pre_delivery_qa_gate.py` checks a run before delivery. `src/scorecard.py` appends a row with columns `run, date, feature, metric, value_pct, numerator, denominator, basis` and writes a timestamped backup before each append. Overlay rendering can keep the source audio with `--keep-audio`.

## Next steps

- Train a player detector natively at full-frame 1280 px to recover recall on small distant players.
- Jersey-number OCR on the sharpest upper-back crops of each tracklet, to reconnect the same player across long gaps and same-team crossings.
- Pitch homography to map image positions to field coordinates, giving real speed gates, sideline filtering, and heatmaps.
- Ball motion interpolation across short occlusions, then pass, reception and turnover tagging.
- Field-hockey-specific re-identification using cues such as socks, stick colour, hair and height.

## Licence

This project is licensed under the GNU Affero General Public License v3.0 (see `LICENSE`). It uses Ultralytics YOLO and can optionally use BoxMOT for re-identification, both of which are AGPL-3.0, so AGPL-3.0 is the matching licence.
