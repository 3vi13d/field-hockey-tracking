"""Shared helpers for the field hockey player tracking pipeline."""
import numpy as np


def iou_matrix(A, B):
    """Pairwise IoU between two lists of [x1, y1, x2, y2] boxes. Returns an (len(A), len(B)) array."""
    A = np.asarray(A, float).reshape(-1, 4)
    B = np.asarray(B, float).reshape(-1, 4)
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)))
    x1 = np.maximum(A[:, None, 0], B[None, :, 0])
    y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2])
    y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])
    bb = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    u = aa[:, None] + bb[None, :] - inter
    return np.where(u > 0, inter / np.maximum(u, 1e-9), 0.0)


def intersection(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def area(a):
    return max(0, a[2] - a[0]) * max(0, a[3] - a[1])


def nms(boxes, thr=0.5):
    """Greedy NMS on [x1, y1, x2, y2, conf] boxes."""
    boxes = sorted(boxes, key=lambda b: -b[4])
    keep = []
    for b in boxes:
        if not any(_iou(b, k) > thr for k in keep):
            keep.append(b)
    return keep


def _iou(a, b):
    it = intersection(a, b)
    u = area(a) + area(b) - it
    return it / u if u > 0 else 0.0


def remove_partial_boxes(boxes):
    """Drop partial (e.g. lower-body) boxes that sit inside a taller, stronger box.

    boxes: [x1, y1, x2, y2, conf, ...] sorted or unsorted; output keeps the input order of the survivors
    by confidence (highest first)."""
    out = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        part = False
        for a_ in out:
            mn = min(area(a_), area(b))
            if mn > 0 and intersection(a_, b) / mn > 0.7 and area(b) < area(a_) \
                    and (b[3] - b[1]) < 0.7 * (a_[3] - a_[1]):
                part = True
                break
        if not part:
            out.append(b)
    return out
