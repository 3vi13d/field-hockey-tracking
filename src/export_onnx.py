#!/usr/bin/env python3
"""Export the YOLO11s player detector and OSNet-x0.25 ReID feature-map model to ONNX (and OpenVINO IR),
then optionally run a short CPU parity and timing check against PyTorch FP32.

The default pipeline keeps using PyTorch weights; exported models are only used when passed explicitly
(for example an .onnx file given to src/reid_embedder.py).

Examples
  python src/export_onnx.py --yolo weights/player.pt --osnet models/osnet_x0_25.pt --out_dir outputs/export --openvino
  python src/export_onnx.py --yolo weights/player.pt --out_dir outputs/export --check --video data/clip1.mp4
  python src/export_onnx.py --osnet models/osnet_x0_25.pt --out_dir outputs/export --check --video data/clip1.mp4 \
      --tracks outputs/tracks_stitched.json
"""
import argparse
import json
import os
import shutil
import time

import cv2
import numpy as np
import safe_output

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)


# ---------------------------------------------------------------- export

def _export_targets(a):
    targets = []
    for weights, suffix in ((a.yolo, ""), (a.osnet, "_featuremaps")):
        if weights:
            stem = os.path.splitext(os.path.basename(weights))[0] + suffix
            targets.append(os.path.join(a.out_dir, stem + ".onnx"))
            if a.openvino:
                targets.append(os.path.join(a.out_dir, stem + "_openvino_model"))
    return targets


def _prepare_export_dir(out_dir, targets):
    for target in targets:
        safe_output.cli_validate(target)
    os.makedirs(out_dir, exist_ok=True)


def export_yolo(weights: str, out_dir: str, imgsz: int = 1280, opset: int = 17, openvino: bool = False) -> dict:
    """Export a YOLO model to ONNX (static batch 1) and optionally to OpenVINO IR."""
    from ultralytics import YOLO
    import tempfile
    stem = os.path.splitext(os.path.basename(weights))[0]
    dst_onnx = os.path.join(out_dir, stem + ".onnx")
    dst_ov = os.path.join(out_dir, stem + "_openvino_model")
    _prepare_export_dir(out_dir, [dst_onnx] + ([dst_ov] if openvino else []))
    made = {}
    # Keep export files away from the directory containing the original weights.
    with tempfile.TemporaryDirectory(prefix="fht_export_") as tmp:
        copied = os.path.join(tmp, os.path.basename(weights))
        shutil.copy2(weights, copied)
        src = str(YOLO(copied).export(format="onnx", imgsz=imgsz, opset=opset, batch=1, dynamic=False,
                                      simplify=True, device="cpu"))
        safe_output.cli_check(dst_onnx)
        shutil.move(src, dst_onnx)
        made["onnx"] = dst_onnx
        if openvino:
            src = str(YOLO(copied).export(format="openvino", imgsz=imgsz, batch=1, dynamic=False, device="cpu"))
            safe_output.backup_directory(dst_ov)
            shutil.move(src, dst_ov)
            made["openvino"] = dst_ov
    return made


class _FeatureMaps:
    """Wrap a ReID network so the exported graph returns spatial feature maps."""

    def __new__(cls, net):
        import torch.nn as nn

        class Wrapper(nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net

            def forward(self, x):
                return self.net.featuremaps(x)

        return Wrapper(net).eval()


def load_osnet(weights: str):
    from pathlib import Path
    from boxmot.reid.core.runtime import ReID
    return ReID(weights=Path(weights), device="cpu", half=False).model.model.eval()


def export_osnet(weights: str, out_dir: str, opset: int = 17, openvino: bool = False, batch: int = 10) -> dict:
    """Export OSNet feature maps ([B, 3, 256, 128] -> [B, C, 16, 8]) to ONNX with a dynamic batch."""
    import torch
    import onnx
    stem = os.path.splitext(os.path.basename(weights))[0] + "_featuremaps"
    dst = os.path.join(out_dir, stem + ".onnx")
    targets = [dst] + ([os.path.join(out_dir, stem + "_openvino_model")] if openvino else [])
    _prepare_export_dir(out_dir, targets)
    net = _FeatureMaps(load_osnet(weights))
    safe_output.cli_check(dst)
    torch.onnx.export(net, torch.randn(batch, 3, 256, 128), dst, opset_version=opset,
                      input_names=["images"], output_names=["featuremaps"],
                      dynamic_axes={"images": {0: "batch"}, "featuremaps": {0: "batch"}}, dynamo=False)
    onnx.checker.check_model(dst)
    made = {"onnx": dst}
    if openvino:
        import openvino as ov
        d = os.path.join(out_dir, stem + "_openvino_model")
        safe_output.backup_directory(d)
        os.makedirs(d, exist_ok=True)
        ov.save_model(ov.convert_model(dst), os.path.join(d, stem + ".xml"))
        made["openvino"] = d
    return made


# ---------------------------------------------------------------- check helpers

def read_frames(video: str, n: int):
    cap = cv2.VideoCapture(video)
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def player_crops(video: str, tracks: str, n: int):
    T = json.load(open(tracks))
    by_frame = {int(f.get("win_frame", i)): f for i, f in enumerate(T["frames"])}
    cap = cv2.VideoCapture(video)
    crops, fi = [], 0
    while len(crops) < n:
        ok, img = cap.read()
        if not ok:
            break
        H, W = img.shape[:2]
        for t in by_frame.get(fi, {}).get("tracks", []):
            x1, y1, x2, y2 = [int(round(v)) for v in t["bbox"]]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            if x2 - x1 >= 8 and y2 - y1 >= 16:
                crops.append(img[y1:y2, x1:x2].copy())
                if len(crops) >= n:
                    break
        fi += 1
    cap.release()
    return crops


def prep_crops(crops) -> np.ndarray:
    b = np.empty((len(crops), 3, 256, 128), np.float32)
    for j, c in enumerate(crops):
        rs = cv2.resize(c, (128, 256), interpolation=cv2.INTER_LINEAR)
        rgb = rs[:, :, ::-1].astype(np.float32) / 255.0
        b[j] = (np.transpose(rgb, (2, 0, 1)) - IMAGENET_MEAN) / IMAGENET_STD
    return b


def match_parity(ref, other, min_iou: float = 0.5):
    """Greedy one-to-one matching by IoU. Returns matched count and mean IoU over matches."""
    ref, other = np.asarray(ref, float).reshape(-1, 4), np.asarray(other, float).reshape(-1, 4)
    if not len(ref) or not len(other):
        return 0, 0.0
    x1 = np.maximum(ref[:, None, 0], other[None, :, 0]); y1 = np.maximum(ref[:, None, 1], other[None, :, 1])
    x2 = np.minimum(ref[:, None, 2], other[None, :, 2]); y2 = np.minimum(ref[:, None, 3], other[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = (ref[:, 2] - ref[:, 0]) * (ref[:, 3] - ref[:, 1])
    ao = (other[:, 2] - other[:, 0]) * (other[:, 3] - other[:, 1])
    M = inter / (ar[:, None] + ao[None, :] - inter + 1e-9)
    ious = []
    while M.max() >= min_iou:
        i, j = np.unravel_index(M.argmax(), M.shape)
        ious.append(M[i, j]); M[i, :] = -1; M[:, j] = -1
    return len(ious), (float(np.mean(ious)) if ious else 0.0)


def _ov_runner(model_path: str, threads: int, fp32: bool):
    import openvino as ov
    if os.path.isdir(model_path):
        xml = [f for f in os.listdir(model_path) if f.endswith(".xml")][0]
        model_path = os.path.join(model_path, xml)
    cfg = {"INFERENCE_NUM_THREADS": threads}
    if fp32:
        cfg["INFERENCE_PRECISION_HINT"] = "f32"
    cm = ov.Core().compile_model(model_path, "CPU", cfg)
    return lambda x: cm(x)[cm.output(0)], str(cm.get_property("INFERENCE_PRECISION_HINT"))


def _ort_runner(path: str, threads: int):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    return lambda x: s.run(None, {name: x})[0]


# ---------------------------------------------------------------- checks

def check_yolo(a, exported: dict) -> dict:
    """End-to-end detector timing through ultralytics predict, plus box parity against PyTorch."""
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(a.threads)
    frames = read_frames(a.video, a.frames)
    kw = dict(imgsz=a.imgsz, conf=a.conf, iou=0.5, classes=[0], device="cpu", verbose=False)
    paths = {"pytorch": a.yolo, "onnxruntime": exported["onnx"]}
    if "openvino" in exported:
        paths["openvino"] = exported["openvino"]
    res, dets = {}, {}
    for name, p in paths.items():
        m = YOLO(p, task="detect")
        for f in frames[:a.warmup]:
            m.predict(f, **kw)
        ts, out = [], []
        for f in frames:
            t0 = time.perf_counter()
            r = m.predict(f, **kw)[0]
            ts.append((time.perf_counter() - t0) * 1000)
            out.append(r.boxes.xyxy.cpu().numpy())
        dets[name] = out
        res[name] = {"ms_per_frame": round(float(np.mean(ts)), 2), "fps": round(1000.0 / float(np.mean(ts)), 2),
                     "boxes_total": int(sum(len(d) for d in out))}
    base = res["pytorch"]["ms_per_frame"]
    for name in res:
        res[name]["speedup_vs_pytorch"] = round(base / res[name]["ms_per_frame"], 3)
        if name != "pytorch":
            matched, ref_total, wsum, wiou = 0, 0, 0, 0.0
            for r_, o_ in zip(dets["pytorch"], dets[name]):
                k, mi = match_parity(r_, o_)
                matched += k; ref_total += len(r_); wsum += k; wiou += mi * k
            res[name].update(ref_boxes=ref_total, matched=matched,
                             mean_iou=round(wiou / wsum, 5) if wsum else None)
    return {"frames": len(frames), "imgsz": a.imgsz, "conf": a.conf, "results": res}


def check_osnet(a, exported: dict) -> dict:
    """Feature-map timing on real player crops (raw model forward, batch --batch) plus cosine parity."""
    import torch
    torch.set_num_threads(a.threads)
    crops = player_crops(a.video, a.tracks, a.crops)
    x = prep_crops(crops)
    batches = [x[i:i + a.batch] for i in range(0, len(x), a.batch)]
    net = _FeatureMaps(load_osnet(a.osnet))

    def run_pt():
        with torch.no_grad():
            return np.concatenate([net(torch.from_numpy(b)).numpy() for b in batches])

    runners = {"pytorch": run_pt, "onnxruntime": None}
    ort_fn = _ort_runner(exported["onnx"], a.threads)
    runners["onnxruntime"] = lambda: np.concatenate([ort_fn(b) for b in batches])
    precision = {}
    if "openvino" in exported:
        for label, fp32 in (("openvino", False), ("openvino_fp32", True)):
            fn, prec = _ov_runner(exported["openvino"], a.threads, fp32)
            runners[label] = (lambda fn: lambda: np.concatenate([fn(b) for b in batches]))(fn)
            precision[label] = prec
    outs, res = {}, {}
    for name, fn in runners.items():
        fn()
        ts = []
        for _ in range(a.repeats):
            t0 = time.perf_counter(); outs[name] = fn(); ts.append((time.perf_counter() - t0) * 1000)
        ms = float(np.median(ts)) * 100.0 / len(crops)
        res[name] = {"ms_per_100_crops": round(ms, 2), "crops_per_s": round(len(crops) * 1000.0 / float(np.median(ts)), 1)}
        if name in precision:
            res[name]["precision"] = precision[name]
    base = res["pytorch"]["ms_per_100_crops"]
    ref = outs["pytorch"].reshape(len(crops), -1)
    for name in res:
        res[name]["speedup_vs_pytorch"] = round(base / res[name]["ms_per_100_crops"], 3)
        if name != "pytorch":
            o = outs[name].reshape(len(crops), -1)
            cos = (ref * o).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(o, axis=1) + 1e-12)
            res[name].update(mean_cosine=round(float(cos.mean()), 7), min_cosine=round(float(cos.min()), 7),
                             max_abs_diff=float(f"{np.abs(ref - o).max():.3g}"))
    return {"crops": len(crops), "batch": a.batch, "results": res}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yolo", help="YOLO player detector weights (.pt)")
    ap.add_argument("--osnet", help="OSNet-x0.25 ReID weights (.pt)")
    ap.add_argument("--out_dir", default="outputs/export")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--openvino", action="store_true", help="also export OpenVINO IR (needs the openvino package)")
    ap.add_argument("--check", action="store_true", help="run a short parity and timing check after export")
    ap.add_argument("--video", help="video for --check")
    ap.add_argument("--tracks", help="tracks JSON with player boxes, used to cut ReID crops for --check")
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--crops", type=int, default=100)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--report", help="write the check report JSON here")
    safe_output.add_cli_args(ap)
    a = ap.parse_args()
    safe_output.configure_cli(a, [a.report] + _export_targets(a))
    if not a.yolo and not a.osnet:
        ap.error("give --yolo and/or --osnet")
    if a.check and not a.video:
        ap.error("--check needs --video")
    if a.check and a.osnet and not a.tracks:
        ap.error("--check with --osnet needs --tracks")

    report = {"threads": a.threads, "exports": {}}
    if a.yolo:
        report["exports"]["yolo"] = export_yolo(a.yolo, a.out_dir, a.imgsz, a.opset, a.openvino)
    if a.osnet:
        report["exports"]["osnet"] = export_osnet(a.osnet, a.out_dir, a.opset, a.openvino, a.batch)
    if a.check:
        if a.yolo:
            report["yolo_check"] = check_yolo(a, report["exports"]["yolo"])
        if a.osnet:
            report["osnet_check"] = check_osnet(a, report["exports"]["osnet"])
    s = json.dumps(report, indent=1)
    print(s)
    if a.report:
        json.dump(report, safe_output.cli_open(a.report, "w"), indent=1)


if __name__ == "__main__":
    main()
