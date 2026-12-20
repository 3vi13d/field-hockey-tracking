#!/usr/bin/env python3
"""Field-hockey-specific ReID embedder using OSNet-x0.25 with green-turf masking
and head/footwear-weighted spatial part pooling.

Why generic pedestrian ReID struggles in field hockey:
  - Same-team players wear identical jerseys and shorts (the torso is mostly noise).
  - Green turf fills 40-60% of a broadcast bounding box.

This module masks green turf pixels using the same HSV thresholds as pitch_mask.py,
runs a single forward pass of OSNet-x0.25 (PyTorch or ONNX Runtime), and pools
separate L2-normalised embeddings for the top 25% (head/hair/skin), middle 45%
(jersey/shorts, downweighted), and bottom 30% (socks/shoes/legs/stick), combined
with lightweight turf-masked HSV+Lab histograms for the head and footwear regions.
"""
from pathlib import Path
import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
# Neutral BGR fill matching ImageNet RGB mean (~124, 116, 104)
NEUTRAL_BGR = np.array([104, 116, 124], dtype=np.uint8)


def turf_mask_crop(bgr: np.ndarray) -> np.ndarray:
    """Return a boolean mask of green-turf pixels using pitch_mask HSV thresholds."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return (h >= 30) & (h <= 95) & (s >= 40) & (v >= 30)


def mask_turf_pixels(bgr: np.ndarray, max_turf_frac: float = 0.92) -> np.ndarray:
    """Replace green-turf background pixels with neutral ImageNet-mean grey."""
    m = turf_mask_crop(bgr)
    if float(m.mean()) >= max_turf_frac:
        return bgr
    out = bgr.copy()
    out[m] = NEUTRAL_BGR
    return out


def part_color_hist(bgr: np.ndarray):
    """Turf-masked HSV+Lab colour histograms for top 25% (head) and bottom 30% (footwear)."""
    h = bgr.shape[0]
    tm = turf_mask_crop(bgr)

    def _region_hist(y0: int, y1: int) -> np.ndarray:
        sub = bgr[y0:y1, :]
        m = ~tm[y0:y1, :]
        if int(m.sum()) < 10:
            m = np.ones((sub.shape[0], sub.shape[1]), dtype=bool)
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(sub, cv2.COLOR_BGR2LAB)
        vec = np.concatenate([
            np.histogram(hsv[:, :, 0][m], bins=12, range=(0, 180))[0].astype(np.float32),
            np.histogram(hsv[:, :, 1][m], bins=6, range=(0, 256))[0].astype(np.float32),
            np.histogram(hsv[:, :, 2][m], bins=6, range=(0, 256))[0].astype(np.float32),
            np.histogram(lab[:, :, 1][m], bins=6, range=(0, 256))[0].astype(np.float32),
            np.histogram(lab[:, :, 2][m], bins=6, range=(0, 256))[0].astype(np.float32),
        ])
        return vec / (np.linalg.norm(vec) + 1e-8)

    y25 = max(1, int(round(0.25 * h)))
    y70 = max(y25 + 1, int(round(0.70 * h)))
    return _region_hist(0, y25), _region_hist(y70, h)


def _l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


class FieldHockeyReID:
    """Fast CPU embedder for player tracklet boundaries.

    Modes:
      - 'part_hf': turf-masked OSNet-x0.25 global + spatial part pooling
        (top 25% head/hair, mid 45% torso downweighted, bottom 30% footwear/socks)
        + turf-masked head/footwear HSV+Lab histograms.
      - 'raw': standard raw-crop OSNet-x0.25 512-d embedding (ablation baseline).
    """

    def __init__(
        self,
        weights_path: str,
        mode: str = "part_hf",
        num_threads: int = 8,
        weights=(0.25, 0.25, 0.05, 0.25, 0.10, 0.10),
    ):
        self.mode = mode
        self.part_weights = weights  # (global, head, torso, foot, head_col, foot_col)
        self.use_onnx = str(weights_path).lower().endswith(".onnx")

        if self.use_onnx:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = num_threads
            self.ort_sess = ort.InferenceSession(
                str(weights_path), sess_options=so, providers=["CPUExecutionProvider"]
            )
            self.ort_in = self.ort_sess.get_inputs()[0].name
            self.net = None
        else:
            import torch
            from boxmot.reid.core.runtime import ReID
            torch.set_num_threads(num_threads)
            reid = ReID(weights=Path(weights_path), device="cpu", half=False)
            self.net = reid.model.model.eval()
            self.ort_sess = None

    def _preprocess(self, crops, mask_turf: bool) -> np.ndarray:
        batch = np.empty((len(crops), 3, 256, 128), dtype=np.float32)
        for j, c in enumerate(crops):
            img = mask_turf_pixels(c) if mask_turf else c
            rs = cv2.resize(img, (128, 256), interpolation=cv2.INTER_LINEAR)
            rgb = rs[:, :, ::-1].astype(np.float32) / 255.0
            batch[j] = (np.transpose(rgb, (2, 0, 1)) - IMAGENET_MEAN) / IMAGENET_STD
        return batch

    def embed_crops(self, crops, batch_size: int = 64) -> np.ndarray:
        """Extract L2-normalised embeddings for a list of BGR player crops."""
        if not crops:
            return np.zeros((0, 1), dtype=np.float32)
        mask_turf = self.mode != "raw"
        w_g, w_h, w_t, w_f, w_ch, w_cf = self.part_weights
        outs = []

        if self.use_onnx:
            for i in range(0, len(crops), batch_size):
                sub = crops[i:i + batch_size]
                x = self._preprocess(sub, mask_turf=mask_turf)
                fmap = self.ort_sess.run(None, {self.ort_in: x})[0]
                if fmap.ndim == 2 or self.mode == "raw":
                    g = fmap if fmap.ndim == 2 else fmap.mean(axis=(2, 3))
                    outs.append(_l2norm(g.astype(np.float32)))
                else:
                    g = _l2norm(fmap.mean(axis=(2, 3)).astype(np.float32))
                    hf = _l2norm(fmap[:, :, 0:4, :].mean(axis=(2, 3)).astype(np.float32))
                    tf = _l2norm(fmap[:, :, 4:11, :].mean(axis=(2, 3)).astype(np.float32))
                    ff = _l2norm(fmap[:, :, 11:16, :].mean(axis=(2, 3)).astype(np.float32))
                    ch_h, ch_f = zip(*(part_color_hist(c) for c in sub))
                    v = np.hstack([
                        g * np.sqrt(w_g), hf * np.sqrt(w_h), tf * np.sqrt(w_t),
                        ff * np.sqrt(w_f), np.vstack(ch_h) * np.sqrt(w_ch),
                        np.vstack(ch_f) * np.sqrt(w_cf),
                    ])
                    outs.append(_l2norm(v))
            return np.vstack(outs)

        import torch
        import torch.nn.functional as F
        with torch.no_grad():
            for i in range(0, len(crops), batch_size):
                sub = crops[i:i + batch_size]
                x = torch.from_numpy(self._preprocess(sub, mask_turf=mask_turf))
                fmap = self.net.featuremaps(x)  # [B, 128, 16, 8]
                g = F.normalize(self.net.forward_head(fmap), dim=1).numpy()
                if self.mode == "raw":
                    outs.append(g)
                else:
                    hf = F.normalize(fmap[:, :, 0:4, :].mean(dim=(2, 3)), dim=1).numpy()
                    tf = F.normalize(fmap[:, :, 4:11, :].mean(dim=(2, 3)), dim=1).numpy()
                    ff = F.normalize(fmap[:, :, 11:16, :].mean(dim=(2, 3)), dim=1).numpy()
                    ch_h, ch_f = zip(*(part_color_hist(c) for c in sub))
                    v = np.hstack([
                        g * np.sqrt(w_g), hf * np.sqrt(w_h), tf * np.sqrt(w_t),
                        ff * np.sqrt(w_f), np.vstack(ch_h) * np.sqrt(w_ch),
                        np.vstack(ch_f) * np.sqrt(w_cf),
                    ])
                    outs.append(_l2norm(v))
        return np.vstack(outs)
