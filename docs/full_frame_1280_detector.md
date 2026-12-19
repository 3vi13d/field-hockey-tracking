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

The baseline detector remains the default. A possible follow-up is to apply duplicate box suppression to the fine-tuned detector before tracking and re-evaluate.