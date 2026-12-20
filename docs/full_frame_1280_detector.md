# Full-frame 1280 player detector fine-tune (experiment, not merged)

This document evaluates fine-tuning the full-frame 1280 detector on full-frame imagery with more complete labels. This change is an experiment and is not merged.

## Goal

The current iter2 detector runs on the full frame at 1280 px. Because it was fine-tuned on overlapping tiles, it misses some players on the benchmark clips, particularly on Clip 2. This experiment fine-tunes the model on full 1920x1080 frames at 1280 px using a mixture of hand labels and automated pitch labels.

## Dataset

The dataset contains full 1920x1080 frames with two classes: class 0 (player) and class 1 (ball).

- Home-ground labelling frames: 207 train frames and 18 validation frames, containing 3,101 hand-labelled player boxes and 181 ball labels (12 px boxes). Held-out home blocks k 0 to 30 and k 330 to 369, plus a 10-frame buffer, are never used.
- Benchmark clips: split in time using label index k. Frames k 0 to 84 are used for training, k 85 to 89 for validation early stopping, k 90 to 99 are an unused buffer, and k 100 to 149 are held out. Held-out frames are never used in training or validation.
- Auto-labels on clip training frames: hand-labelled player boxes are supplemented with auto-labels from overlapping-tile iter2 detections. Detections are kept if their foot point falls inside the pitch region (margin 0.6 box heights). The confidence threshold is 0.25, or 0.10 if a detection in a neighbouring sampled frame overlaps it with IoU >= 0.4. Detections duplicating a hand box are dropped. Off-field detections are left unlabelled so they are learned as background.
- Clip split breakdown:
  - Clip 1: 85 train, 5 val, 486 hand boxes, 922 auto boxes, mean 15.64 boxes per frame.
  - Clip 2: 85 train, 5 val, 540 hand boxes, 936 auto boxes, mean 16.40 boxes per frame.
  - Clip 3: 85 train, 5 val, 493 hand boxes, 1,112 auto boxes, mean 17.83 boxes per frame.
- Total dataset size: 462 train images and 33 validation images.

## Training

Fine-tuning started from the iter2 YOLO11s weights:
- Epochs: 6
- Image size: 1280
- Batch size: 4
- Frozen layers: first 10 layers
- Optimizer: AdamW, lr0 0.001
- Augmentation: mosaic off
- Hardware: CPU
- Wall time: 1,298 s (about 22 minutes)

Validation metrics on the 33 validation images (578 total instances):
- Overall: mAP50 0.782, mAP50-95 0.562
- Player (560 instances): P 0.938, R 0.950, mAP50 0.966, mAP50-95 0.772
- Ball (18 instances): P 0.675, R 0.611, mAP50 0.597, mAP50-95 0.351

## Evaluation Pipeline

Both detectors are evaluated through the standard tracking pipeline:
- Full-frame 1280 detection with BoT-SORT
- v3 pitch mask (margin 0.6)
- v3 kit labels
- Offline stitcher
- Scored against hand-labelled players with Hungarian matching at IoU >= 0.5

## Results

### Full Clip Results (k 0 to 149)

| Clip | Detector | Matched | Swaps | Dominant-ID share | Collisions cross/same |
|---|---|---|---|---|---|
| Clip 1 (821 boxes) | Baseline | 798 (97.2%) | 15 | 67.6% | 3/1 |
| Clip 1 | Fine-tuned | 812 (98.9%) | 18 | 75.5% | 3/0 |
| Clip 2 (900 boxes) | Baseline | 807 (89.7%) | 24 | 63.9% | 4/2 |
| Clip 2 | Fine-tuned | 870 (96.7%) | 25 | 70.7% | 4/0 |
| Clip 3 (802 boxes) | Baseline | 750 (93.5%) | 21 | 75.9% | 3/0 |
| Clip 3 | Fine-tuned | 774 (96.5%) | 58 | 54.7% | 6/0 |
| **Total** | **Baseline** | **2,355** | **60** | | |
| **Total** | **Fine-tuned** | **2,456 (+101)** | **101** | | |

### Held-out Slice Results (k 100 to 149)

These frames were never seen in training or validation:

| Clip | Labelled boxes | Baseline matched | Fine-tuned matched | Baseline swaps | Fine-tuned swaps |
|---|---|---|---|---|---|
| Clip 1 | 285 | 278 | 282 | 5 | 2 |
| Clip 2 | 300 | 287 | 295 | 4 | 4 |
| Clip 3 | 249 | 231 | 240 | 10 | 23 |
| **Total** | **834** | **796** | **817 (+21)** | **19** | **29** |

On the training slice (k 0 to 99), swaps changed as follows:
- Clip 1: 9 to 15
- Clip 2: 20 to 21
- Clip 3: 11 to 35

### Clip 3 Error Analysis

The fine-tuned model caused substantial degradation on Clip 3:
- Detection count: 17.13 boxes per frame for fine-tuned vs 14.35 for baseline.
- Overlapping duplicate boxes: 0.96 overlapping pairs per frame for fine-tuned vs 0.08 for baseline.
- Track fragmentation: before stitching, Clip 3 had 257 track IDs with the fine-tuned model vs 77 for baseline. After stitching, it had 136 vs 52.
- Stitching impact: the offline stitcher does not fully repair the tracks fragmented by extra duplicate and partial detections.
- Cross-team collisions rose from 3 to 6.

### Runtime

Detection wall time remains essentially unchanged on CPU for 30 s clips:
- Clip 1: 98.4 s baseline vs 99.4 s fine-tuned
- Clip 2: 90.8 s baseline vs 94.0 s fine-tuned
- Clip 3: 92.5 s baseline vs 94.9 s fine-tuned
- Overall range: about 91 to 99 s per clip for both models.

### Ball Detection Check

Evaluated on held-out home blocks with a hit defined as a detection within 15 px of the labelled ball:
- HO1 (11 visible balls): baseline had 0 hits, fine-tuned had 3 hits. Detections on frames where the ball is labelled not visible dropped from 14 to 3.
- HO2 (31 visible balls): baseline had 12 hits, fine-tuned had 10 hits.
- Ball detection was not the primary goal and remains weak.

## Decision

Not merged. 

While the fine-tune increases recall (+101 matched player boxes across full clips and +21 on held-out slices), tracking consistency drops. Held-out ID swaps increase from 19 to 29, driven by track fragmentation in Clip 3, and full-clip swaps rise from 60 to 101. 

The baseline detector remains the default. The follow-up tests of duplicate box suppression and hybrid merging are reported in the last section; none of them met the merge rule.

## Zero-retraining fixes for the ID-swap spike

### Method and limitation

Raw per-frame detector outputs were not saved, only the tracker outputs. BoT-SORT writes Kalman-filtered box coordinates, and low-score boxes (0.10 to 0.25) appear in its output only when they were matched to an existing track. Every variant below, including the two references, was re-tracked by replaying these saved tracker boxes through the identical BoT-SORT configuration, followed by the v3 pitch mask (margin 0.6), v3 kit labels, the offline stitcher, and the standard evaluation. No detector was re-run.

Because replaying smoothed tracker boxes differs slightly from feeding raw detector boxes, the replayed baseline and ff1280 references differ slightly from their published figures. All experimental variants are therefore evaluated directly against the replayed references. Published numbers from the original pipeline are included at the top of the table for context.

The filters are implemented in `src/detection_filters.py` and operate on cached detection files generated via `track_players.py --dets_out`.

### Evaluation results

| Variant | Clip 1 full matched/swaps | Clip 2 full matched/swaps | Clip 3 full matched/swaps | Total full matched/swaps | Clip 1 held-out matched/swaps | Clip 2 held-out matched/swaps | Clip 3 held-out matched/swaps | Total held-out matched/swaps |
|---|---|---|---|---|---|---|---|---|
| Baseline, published | 798/15 | 807/24 | 750/21 | 2355/60 | 278/5 | 287/4 | 231/10 | 796/19 |
| ff1280, published | 812/18 | 870/25 | 774/58 | 2456/101 | 282/2 | 295/4 | 240/23 | 817/29 |
| Baseline, replayed | 797/16 | 804/21 | 749/16 | 2350/53 | 278/5 | 286/3 | 231/8 | 795/16 |
| ff1280, replayed | 810/14 | 867/20 | 766/42 | 2443/76 | 282/1 | 294/3 | 239/17 | 815/21 |
| Containment dedup 0.70 | 810/14 | 865/15 | 762/38 | 2437/67 | 282/1 | 294/2 | 237/16 | 813/19 |
| Containment dedup 0.75 | 810/14 | 866/15 | 764/41 | 2440/70 | 282/1 | 294/2 | 239/17 | 815/20 |
| Containment dedup 0.80 | 810/14 | 867/16 | 764/40 | 2441/70 | 282/1 | 294/2 | 239/17 | 815/20 |
| Y-band, 2 bands (cut y2 560; far conf 0.10 NMS 0.50, near conf 0.30 NMS 0.40) | 808/16 | 865/13 | 760/41 | 2433/70 | 280/2 | 294/2 | 236/18 | 810/22 |
| Y-band, 2 bands (cut 560; near conf 0.25 NMS 0.45) | 810/15 | 867/16 | 762/43 | 2439/74 | 282/1 | 294/2 | 238/18 | 814/21 |
| Y-band, 3 bands (cuts 530, 660; conf 0.10/0.20/0.30, NMS 0.50/0.45/0.40) | 808/15 | 865/13 | 761/41 | 2434/69 | 280/1 | 294/2 | 237/18 | 811/21 |
| Y-band, 3 bands mild (cuts 530, 660; conf 0.10/0.15/0.25, NMS 0.50/0.50/0.45) | 810/15 | 867/16 | 763/45 | 2440/76 | 282/1 | 294/2 | 238/18 | 814/21 |
| Containment 0.75 + 2-band y-band (first 2-band setting) | 808/16 | 865/12 | 760/41 | 2433/69 | 280/2 | 294/2 | 236/18 | 810/22 |
| Containment 0.75 + 3-band mild y-band | 810/15 | 866/12 | 762/41 | 2438/68 | 282/1 | 294/2 | 238/18 | 814/21 |
| Hybrid merge (baseline primary, add ff1280 box only if IoU < 0.30 and containment < 0.75 with every baseline box) | 800/13 | 844/27 | 761/21 | 2405/61 | 280/6 | 290/6 | 236/10 | 806/22 |

### Findings

- Containment deduplication preserves most of the recall gain (total full matched 2,437 to 2,441 vs replayed baseline 2,350), but Clip 3 swaps remain elevated (38 to 41 full and 16 to 17 held-out, compared to 16 and 8 for the replayed baseline). The strongest setting (0.70 threshold) yields 19 held-out swaps overall versus 16 for the replayed baseline.
- Why containment deduplication does little: the overlapping duplicate boxes produced by ff1280 are primarily side-by-side detections of similar height (median IoU 0.39, median containment 0.66) rather than smaller boxes nested inside larger ones. Pairs with containment > 0.75 appear at 0.246 per frame on Clip 3 in ff1280 versus 0.025 in baseline, whereas broader overlapping pairs appear at 0.96 per frame versus 0.08.
- Y-band filtering reduces Clip 2 swaps (down to 12 or 13 on full), but fails to fix Clip 3 swaps (41 to 45 full), leaving held-out swaps between 21 and 22 across all variations.
- Hybrid merging brings Clip 3 swaps back to (21 full and 10 held-out, about the replayed baseline level of 16 and 8), but it degrades Clip 2 (swaps rise from 21 to 27 full, and 3 to 6 held-out) as well as Clip 1 held-out swaps (rising from 5 to 6). Totals reach 2,405 matched / 61 swaps full and 806 / 22 held-out. In addition, it requires running both models, roughly doubling detection compute to about 91 to 99 seconds per 30-second clip per detector on CPU.
- Standalone filter runtime overhead is negligible: under 0.2 seconds per 30-second clip.

### Decision

The merge rule requires that any accepted fix maintain held-out matched > 796 and full matched > 2,355 while keeping ID swaps <= 19 on held-out and <= 60 on full, with no clip losing matched boxes and no runtime overhead. None of the zero-retraining post-processing solutions satisfy this rule: the containment and y-band filters fail to suppress Clip 3 swaps sufficiently, while the hybrid merge increases swaps on Clip 1 and Clip 2 and doubles detection runtime. Consequently, the PR remains open and unmerged, and the baseline detector remains the default.
