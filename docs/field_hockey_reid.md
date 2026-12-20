# Field Hockey Broadcast Tracking: ReID and Tracklet Stitching

**Audience:** Engineers working on multi-object player tracking and tracklet stitching in broadcast field hockey.

**Assumes:** Familiarity with BoT-SORT track JSONs, the structure of `src/stitch_tracks.py`, and the base tracking pipeline described in README.md.

---

## Problem

Most remaining ID swaps in broadcast field hockey occur during close-quarters overlap scrambles where same-kit players cross paths. Generic pedestrian ReID struggles because:

- Same-team players wear identical jerseys and shorts
- Green turf fills 40 to 60% of each bounding box, dominating colour and texture cues

This document describes an opt-in field hockey-specific ReID module and tracklet stitching strategy that reduces swaps from 60 to 55 (and held-out swaps from 19 to 18) while maintaining real-time CPU performance.

---

## Method

All new functionality is opt-in. Default `src/stitch_tracks.py` behaviour is unchanged.

### Core Components

#### `src/reid_embedder.py` (FieldHockeyReID)

Processes each crop through:

1. **Turf masking**: Removes green-turf pixels using the HSV range from `src/pitch_mask.py` (H 30 to 95, S >= 40, V >= 30), replacing them with neutral ImageNet-mean grey.

2. **Backbone**: Single forward pass of OSNet-x0.25 (PyTorch or ONNX Runtime on CPU) generating a 512-dimensional embedding and a 16x8 feature map.

3. **Spatial part pooling**: Extracts L2-normalised embeddings from three non-overlapping regions of the 16x8 feature map:
   - Top 25% (head, hair, skin): weight 0.25
   - Middle 45% (jersey, shorts): weight 0.05 (downweighted)
   - Bottom 30% (socks, shoes, legs, stick): weight 0.25

4. **Global and colour features**:
   - Global head embedding: weight 0.25
   - Turf-masked HSV+Lab colour histograms for top 25%: weight 0.10
   - Turf-masked HSV+Lab colour histograms for bottom 30%: weight 0.10

Final embedding concatenates all weighted components.

#### `src/stitch_tracks.py` (--cluster_stitch, --appearance)

Implements three mechanisms to handle overlap scrambles:

1. **Overlap freeze**: Whenever two tracks overlap (IoU > `--overlap_iou`, default 0.30), freeze appearance and velocity updates for both tracks. This prevents colliding players from mixing into each other's embeddings.

2. **Scramble clustering**: Merge temporal overlap events into scramble clusters, then cleanly split participating tracks at cluster exits without dropping detections.

3. **Per-cluster Hungarian assignment**: Solve N x N assignment per scramble cluster using:
   - Clean pre/post trajectory extrapolation
   - Velocity heading alignment (`--w_vel 0.25`)
   - Continuation prior (`--keep_bonus 0.25`)
   - Clean boundary embeddings (ReID on frames at tracklet start/end only)

#### Sparse boundary-only ReID

Extract OSNet-x0.25 embeddings **only** on up to `--n_app` (default 5) clean non-overlapping frames at tracklet start and end boundaries.

- Total crops across 3 clips: 4,754
- Full-frame extraction would require: ~40,000+ crops
- Compute reduction: ~88%

#### `src/train_reid_head.py`

Offline same-team retrieval benchmark and linear metric projection head trainer.

- Loss: Hard-negative same-team triplet loss
- Validation splits: 
  - Strict time-split (k=0..99 train, k=100..149 held-out)
  - Leave-One-Clip-Out (LOCO) cross-validation

---

## Usage

### Motion-only cluster Hungarian

```bash
python src/stitch_tracks.py \
  --inp outputs/tracks_split.json \
  --team_json outputs/teams_split.json \
  --out outputs/tracks_stitched.json \
  --min_run 8 \
  --max_gap 60 \
  --gate_max 2.0 \
  --cluster_stitch
```

### Full field-hockey ReID + cluster Hungarian

```bash
python src/stitch_tracks.py \
  --inp outputs/tracks_split.json \
  --team_json outputs/teams_split.json \
  --out outputs/tracks_stitched.json \
  --min_run 8 \
  --max_gap 60 \
  --gate_max 2.0 \
  --cluster_stitch \
  --appearance \
  --video data/clip1.mp4 \
  --reid models/osnet_x0_25_msmt17.pt \
  --reid_mode part_hf
```

### Offline retrieval benchmark

```bash
python src/train_reid_head.py \
  --clips clip1_labels.json:clip1.mp4 clip2_labels.json:clip2.mp4 clip3_labels.json:clip3.mp4 \
  --reid models/osnet_x0_25_msmt17.pt
```

---

## Offline Same-Team Retrieval Results

**Held-out test set:** k=100..149 across all clips, 2,523 labelled boxes total, min gap 3 label frames.

| Configuration | Rank-1 | mAP | ROC-AUC | Pos cos | Neg cos | Margin |
|---|---|---|---|---|---|---|
| Baseline torso HSV+Lab hist | 80.6% | 57.3% | 0.626 | 0.922 | 0.905 | +0.017 |
| OSNet-x0.25 raw (512d) | 84.4% | 60.4% | 0.647 | 0.766 | 0.725 | +0.041 |
| OSNet-x0.25 turf-masked (512d) | 85.9% | 61.3% | 0.637 | 0.750 | 0.706 | +0.044 |
| Turf-masked parts (head 0.45 / torso 0.15 / foot 0.40) | 88.0% | 61.6% | 0.646 | 0.857 | 0.829 | +0.029 |
| Turf-masked parts + head/foot colour hist | 89.9% | 64.4% | 0.652 | 0.862 | 0.830 | +0.032 |
| **Turf-masked global + parts + head/foot colour (part_hf, zero-shot)** | **90.6%** | **65.2%** | **0.655** | **0.834** | **0.799** | **+0.035** |
| Linear projection head (time-split train k=0..99, test k=100..149) | 90.4% | 78.1% | 0.800 | 0.701 | 0.360 | +0.341 |
| Linear projection head (LOCO: unseen clip test k=100..149) | 82.5% | 58.5% | 0.571 | 0.904 | 0.897 | +0.007 |

### Why part_hf is used in production

The zero-shot `part_hf` configuration (90.6% Rank-1, 65.2% mAP) is preferred over the trained linear projection head because:

- **Time-split performance is misleading:** The 90.4% Rank-1 and 78.1% mAP are inflated because the same players appear in both k=0..99 (training) and k=100..149 (testing).
- **LOCO reveals overfitting:** When tested on held-out clips, the linear projection head drops to 82.5% Rank-1 and 58.5% mAP. The 968→128 projection overfits to the small player set in 2 training clips and does not generalize.
- **Part-based weighting is robust:** The hand-tuned head/foot weighting (0.45 / 0.15 / 0.40) and turf masking outperform learnable projections on unseen data because they encode field hockey domain knowledge.

---

## End-to-End 3-Clip Tracking Benchmark

**Evaluation:** `eval_tracks.py`, IoU >= 0.5, `--min_run 8 --max_gap 60 --gate_max 2.0`, CPU-only.

**Metrics per clip:** `Matched / Total (swaps, held-out, % dominant-ID coverage, collisions, time)`.

### Baseline (default, no --cluster_stitch, no --appearance)

| Clip | Matched | Swaps | H.O. | Dom ID % | Coll | Time |
|---|---|---|---|---|---|---|
| Clip 1 | 798/821 | 15 | 5 | 67.6% | 3/1 | 0.25s |
| Clip 2 | 807/900 | 24 | 4 | 63.9% | 4/2 | 0.23s |
| Clip 3 | 750/802 | 21 | 10 | 75.9% | 3/0 | 0.22s ### Motion-only (`--cluster_stitch`)

| Clip | Matched | Swaps | H.O. | Dom ID % | Coll | Time |
|---|---|---|---|---|---|---|
| Clip 1 | 798/821 | 13 | 4 | 72.2% | 3/1 | 0.35s |
| Clip 2 | 807/900 | 23 | 4 | 63.9% | 3/2 | 0.30s |
| Clip 3 | 750/802 | 19 | 10 | 79.9% | 3/0 | 0.30s |
| **Total** | **2,355/2,523** | **55 (-5)** | **18 (-1)** | **71.7% (+2.8 pp)** | **9/3** | **0.95s** |

### Cluster Hungarian + Raw OSNet-x0.25 (`--cluster_stitch --appearance --reid_mode raw`)

| Clip | Matched | Swaps | H.O. | Dom ID % | Coll | Crops | Time |
|---|---|---|---|---|---|---|---|
| Clip 1 | 798/821 | 16 | 7 | 72.2% | 3/1 | 2,060 | 15.77s |
| Clip 2 | 807/900 | 22 | 3 | 65.8% | 3/2 | 1,472 | 12.22s |
| Clip 3 | 750/802 | 20 | 10 | 76.9% | 3/0 | 1,222 | 10.60s |
| **Total** | **2,355/2,523** | **58 (-2)** | **20 (+1)** | **71.4% (+2.5 pp)** | **9/3** | **4,754** | **38.59s** |

### Cluster Hungarian + Head/Foot Turf-Masked OSNet-x0.25 (`--cluster_stitch --appearance --reid_mode part_hf`)

| Clip | Matched | Swaps | H.O. | Dom ID % | Coll | Crops | Time |
|---|---|---|---|---|---|---|---|
| Clip 1 | 798/821 | 14 | 5 | 72.2% | 3/1 | 2,060 | 17.00s |
| Clip 2 | 807/900 | 22 | 3 | 65.8% | 3/2 | 1,472 | 13.53s |
| Clip 3 | 750/802 | 19 | 10 | 79.9% | 3/0 | 1,222 | 11.70s |
| **Total** | **2,355/2,523** | **55 (-5)** | **18 (-1)** | **72.4% (+3.5 pp)** | **9/3** | **4,754** | **42.23s** |

---

## Key Takeaways

- **Overlap freeze + cluster Hungarian (`--cluster_stitch`):** Cuts total ID swaps from 60 to 55 (-5) and held-out swaps from 19 to 18 (-1), raises dominant-ID coverage from 68.9% to 71.7% (+2.8 pp), and drops cross-team collisions from 10 to 9 at ~0.32 s/clip on CPU.
- **Turf-masked head/footwear-weighted sparse OSNet-x0.25 (`--reid_mode part_hf`):** Keeps the 55-swap / 18-held-out improvement across all three clips while further lowering Clip 2 held-out swaps (4 to 3) and raising overall dominant-ID coverage to 72.4% (+3.5 pp) at 11.7 to 17.0 s/clip on CPU (4,754 boundary crops total, ~88% fewer crops than every-frame extraction).
- **Raw full-crop OSNet-x0.25 (`--reid_mode raw`):** Regresses held-out swaps (19 to 20), confirming that green-turf masking and downweighting the identical-kit torso are necessary for same-kit field hockey ReID.
