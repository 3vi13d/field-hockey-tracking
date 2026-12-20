# CPU inference benchmark: ONNX Runtime and OpenVINO

This document helps engineers decide whether to run the player detector or the ReID model on exported runtimes on CPU. It assumes familiarity with YOLO and ONNX.

## Models and Export Details

Two models were evaluated:
- YOLO11s player detector: exported at imgsz 1280, opset 17, static batch 1.
- OSNet-x0.25 spatial feature-map model: input `[B, 3, 256, 128]`, output `[B, 128, 16, 8]`, dynamic batch.

The tool `src/export_onnx.py` exports `--yolo` and/or `--osnet` to ONNX, generates OpenVINO IR when passing `--openvino`, and runs a parity and timing validation when passing `--check` (requires `--video`, and `--tracks` for ReID crops). The default pipeline continues to use PyTorch weights; exported models are used only when passed explicitly.

## Benchmark Environment and Method

- Hardware: Intel Xeon CPU, 8 cores, 8 threads.
- Software: PyTorch 2.16.0+cpu, Ultralytics 8.4.244, ONNX Runtime 1.32.0, OpenVINO 2026.5.1, ONNX 1.24.0.
- Execution: Single process with 8 threads, one warmup pass. The host is shared, so absolute latencies fluctuate across runs; speedup ratios within a single run serve as the primary comparison.
- YOLO test: 50 frames of Clip 1 evaluated end-to-end via Ultralytics predict (preprocessing, inference, NMS) at imgsz 1280, conf 0.10, player class only. Parity is assessed by greedy one-to-one bounding box matching at IoU >= 0.5 against PyTorch detections, reporting mean IoU over matches.
- OSNet test: 100 real player crops from Clip 1, batch size 10, median of 5 timed repeats measuring raw forward passes only (preprocessing excluded). Parity is measured using cosine similarity of flattened feature maps against PyTorch, along with maximum absolute difference.

## YOLO11s Detector Results

| Runtime | ms/frame | fps | Speedup vs PyTorch | Boxes | Matched / reference boxes | Mean IoU |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| PyTorch FP32 | 86.57 | 11.55 | 1.00x | 973 | 973 / 973 | 1.00000 |
| ONNX Runtime CPU | 239.12 | 4.18 | 0.362x | 951 | 946 / 973 | 0.99218 |
| OpenVINO CPU (default bfloat16) | 57.34 | 17.44 | 1.51x | 950 | 943 / 973 | 0.98472 |

## OSNet-x0.25 ReID Results

| Runtime | ms/100 crops | crops/s | Speedup | Mean cosine | Min cosine | Max abs diff |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| PyTorch FP32 | 410.90 | 243.4 | 1.00x | 1.0000000 | 1.0000000 | 0.0 |
| ONNX Runtime CPU | 172.47 | 579.8 | 2.382x | 1.0000000 | 0.9999998 | 1.01e-05 |
| OpenVINO CPU default (bfloat16) | 53.92 | 1854.4 | 7.621x | 0.9986252 | 0.9693325 | 1.26 |

## Follow-up Findings

- OpenVINO selects bfloat16 by default on this CPU because the processor supports AVX512-BF16 and AMX-BF16. Forcing FP32 for OSNet achieved mean cosine 0.9999905, min cosine 0.9999766, and max absolute difference 0.0203, while retaining a 6.56x to 14.17x speedup over PyTorch across runs. OpenVINO FP32 preserves near-exact parity while remaining substantially faster.
- Forcing OpenVINO YOLO to FP32 matched ONNX Runtime parity (mean IoU 0.99218 at conf 0.10), but it was not consistently faster than PyTorch across runs (recording 0.74x in one run).
- The 27 PyTorch detections missing from exported runtimes at conf 0.10 all fell between confidence 0.101 and 0.128, right above the threshold floor. At conf 0.25, ONNX Runtime and OpenVINO FP32 matched 895 of 898 PyTorch boxes with a mean IoU of 0.99323.
- Under heavier background load, absolute times shifted (PyTorch YOLO ranged from roughly 79 to 229 ms/frame), but runtime rankings remained stable for ReID: both ONNX Runtime and OpenVINO were consistently faster than PyTorch. YOLO ONNX Runtime remained slower than PyTorch in most runs.

## Decision

- OSNet-x0.25: ONNX Runtime provides a safe speedup (roughly 2.2x to 2.4x in lightly loaded runs) with exact numerical parity. OpenVINO FP32 is faster still, maintaining near-exact parity.
- YOLO11s: Keep PyTorch for now. ONNX Runtime was slower end-to-end, and default OpenVINO, while faster, uses bfloat16 which drops below the 0.99 mean IoU parity threshold.

## Usage Commands

Export models to ONNX and OpenVINO IR:
```bash
python src/export_onnx.py --yolo weights/player.pt --osnet models/osnet_x0_25.pt --out_dir outputs/export --openvino
```

Export and run parity plus timing verification:
```bash
python src/export_onnx.py --yolo weights/player.pt --osnet models/osnet_x0_25.pt --out_dir outputs/export --openvino --check --video data/clip1.mp4 --tracks outputs/tracks_stitched.json
```