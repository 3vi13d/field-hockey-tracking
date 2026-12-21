# Experiment: jersey-number OCR for long-gap tracklet stitching

Status: experiment, not part of the default pipeline. The OCR readings are not reliable enough to link tracklets, so the stitcher is unchanged.

## Goal

The offline stitcher only links tracklets of the same team across gaps of up to 60 frames (2 s). The idea tested here was to read jersey numbers from the sharpest crops of each tracklet, then use a matching number to reconnect the same player across longer gaps or same-team crossings, and a conflicting number to block a wrong link.

## Method

- Engine: RapidOCR 1.4.4 (PP-OCR ONNX models) on CPU, fully local.
- Input: full-frame 1280 px player tracks from BoT-SORT.
- For each tracklet, boxes at least 55 px tall, not clipped by the frame edge, with confidence >= 0.30 are candidates.
- The crop is the full player box widened by 15% on each side. Crops are ranked by sharpness (variance of the Laplacian). The top 12 crops, at most one per 6 frames, are upscaled 3x.
- Each crop is read twice, in original colours and inverted.
- A reading counts if it is 1 or 2 digits (1 to 99) with recognition score >= 0.5.
- The tracklet number is a confidence-weighted majority vote, accepted only with at least 2 agreeing readings and at least half of the vote weight. Otherwise the tracklet abstains.

## Results

A tracklet is assigned to the labelled player it matches (IoU >= 0.5) on the most label frames. Only labelled players with a recorded shirt number are scored.

| Clip | Labelled player | Shirt number | Tracklets | Predicted | Correct | Wrong | Abstained | Precision | Recall | Median label box height (px) |
|---|---|---|---|---|---|---|---|---|---|---|
| Clip 1 | P1 | 22 | 2 | 1 | 1 | 0 | 1 | 1.00 | 0.50 | 118 |
| Clip 1 | P2 | 5 | 3 | 1 | 0 | 1 | 2 | 0.00 | 0.00 | 134 |
| Clip 1 | P3 | 5 | 3 | 3 | 3 | 0 | 0 | 1.00 | 1.00 | 140 |
| Clip 1 | P4 | 17 | 4 | 3 | 0 | 3 | 1 | 0.00 | 0.00 | 110 |
| Clip 1 | P5 | 6 | 6 | 3 | 1 | 2 | 3 | 0.33 | 0.17 | 108 |
| Clip 1 | P6 | 22 | 4 | 3 | 1 | 2 | 1 | 0.33 | 0.25 | 100 |
| Clip 1 | total | | 22 | 14 | 6 | 8 | 8 | 0.43 | 0.27 | |
| Clip 2 | P2 | 21 | 2 | 2 | 0 | 2 | 0 | 0.00 | 0.00 | 110 |
| Clip 2 | total | | 2 | 2 | 0 | 2 | 0 | 0.00 | 0.00 | |
| Clip 3 | P1 | 21 | 8 | 1 | 1 | 0 | 7 | 1.00 | 0.13 | 131 |
| Clip 3 | P2 | 4 | 5 | 0 | 0 | 0 | 5 | n/a | 0.00 | 135 |
| Clip 3 | P3 | 8 | 2 | 0 | 0 | 0 | 2 | n/a | 0.00 | 105 |
| Clip 3 | P4 | 18 | 3 | 1 | 0 | 1 | 2 | 0.00 | 0.00 | 120 |
| Clip 3 | P6 | 27 | 1 | 1 | 1 | 0 | 0 | 1.00 | 1.00 | 145 |
| Clip 3 | total | | 19 | 3 | 2 | 1 | 16 | 0.67 | 0.11 | |

Across the three clips, 43 tracklets belong to labelled players with a known number. 19 of them got a prediction, 8 were correct and 11 were wrong, so precision is 0.42 and recall is 0.19. Many tracklets that do not match any labelled player also got a number (17 on Clip 1, 5 on Clip 2, 13 on Clip 3), and those readings cannot be checked.

Runtime per 30 s clip on CPU (8 threads): 311 s on Clip 1, 280 s on Clip 2, 227 s on Clip 3, almost all of it in OCR.

## Diagnosis

- Resolution is the bottleneck. Labelled player boxes are about 80 to 145 px tall, so the digits on the shirt are only about 15 to 30 px tall. At that size digits blur together, and the recogniser often returns a single digit or a wrong pair.
- Typical errors: a two-digit number read as one of its digits (22 read as 2), digits swapped or invented (17 read as 5, 2 or 7), and 21 read as 1.
- Because wrong reads are common and confident, a number match across a long gap would link different players, and a number conflict would block correct links. The stitcher was therefore not changed, and no stitching benchmark with OCR is reported.

## Possible next steps

- Use crops from closer camera views, or a detector and recogniser trained on jersey digits rather than scene text.
- Treat OCR as a weak cue that only confirms a link already supported by motion, never as the only reason to link.

## Files

- `jersey_ocr.py`: runs OCR per tracklet and writes one JSON with predictions, vote tallies and raw readings.
- `eval_ocr.py`: scores those predictions against labelled shirt numbers.

Videos, labels, tracks and OCR outputs are not included in this repository.
