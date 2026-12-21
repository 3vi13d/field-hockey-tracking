#!/usr/bin/env python3
"""Homography projection helpers for turf-pinned ball trails and pitch-space physics."""
import numpy as np

METERS_TO_YARDS = 1.0 / 0.9144


class HomographySequence:
    """Per-frame image-to-pitch (yards) homography sequence with cached inverses."""

    def __init__(self, H_img_to_pitch_yd, valid_mask=None):
        H = np.asarray(H_img_to_pitch_yd, dtype=np.float64)
        if H.ndim != 3 or H.shape[1:] != (3, 3):
            raise ValueError(f"Expected H shape (N, 3, 3), got {H.shape}")
        n = H.shape[0]
        if valid_mask is None:
            mask = np.ones(n, dtype=bool)
        else:
            mask = np.asarray(valid_mask, dtype=bool).copy()
            if mask.shape != (n,):
                raise ValueError(f"Expected valid_mask shape ({n},), got {mask.shape}")

        H_inv = np.zeros_like(H)
        for i in range(n):
            if not mask[i]:
                continue
            hi = H[i]
            if not np.all(np.isfinite(hi)):
                mask[i] = False
                continue
            det = float(np.linalg.det(hi))
            if abs(det) < 1e-12:
                mask[i] = False
                continue
            try:
                inv = np.linalg.inv(hi)
            except np.linalg.LinAlgError:
                mask[i] = False
                continue
            if not np.all(np.isfinite(inv)):
                mask[i] = False
                continue
            H_inv[i] = inv

        self.H = H
        self.H_inv = H_inv
        self.valid_mask = mask

    def __len__(self):
        return int(self.H.shape[0])

    def is_valid(self, frame):
        idx = int(frame)
        return 0 <= idx < len(self.valid_mask) and bool(self.valid_mask[idx])

    def img_to_pitch(self, frame, x, y):
        if not self.is_valid(frame):
            return None
        H = self.H[int(frame)]
        w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
        if abs(w) < 1e-6:
            return None
        wx = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w
        wy = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w
        if not (np.isfinite(wx) and np.isfinite(wy)):
            return None
        return (float(wx), float(wy))

    def pitch_to_img(self, frame, wx, wy):
        if not self.is_valid(frame):
            return None
        Hi = self.H_inv[int(frame)]
        w = Hi[2, 0] * wx + Hi[2, 1] * wy + Hi[2, 2]
        if abs(w) < 1e-6:
            return None
        u = (Hi[0, 0] * wx + Hi[0, 1] * wy + Hi[0, 2]) / w
        v = (Hi[1, 0] * wx + Hi[1, 1] * wy + Hi[1, 2]) / w
        if not (np.isfinite(u) and np.isfinite(v)) or abs(u) > 1e5 or abs(v) > 1e5:
            return None
        return (float(u), float(v))

    def reproject_point(self, src_frame, dst_frame, x, y):
        if int(src_frame) == int(dst_frame):
            return (float(x), float(y))
        wp = self.img_to_pitch(src_frame, x, y)
        if wp is None:
            return None
        return self.pitch_to_img(dst_frame, wp[0], wp[1])

    def pitch_distance_yd(self, f1, p1, f2, p2):
        w1 = self.img_to_pitch(f1, p1[0], p1[1])
        w2 = self.img_to_pitch(f2, p2[0], p2[1])
        if w1 is None or w2 is None:
            return None
        return float(np.hypot(w2[0] - w1[0], w2[1] - w1[1]))

    def pitch_speed_yd_s(self, f1, p1, f2, p2, fps=29.97):
        dt = abs(int(f2) - int(f1)) / float(fps)
        if dt <= 0.0:
            return None
        d = self.pitch_distance_yd(f1, p1, f2, p2)
        if d is None:
            return None
        return float(d / dt)

    def interpolate_point(self, f_a, p_a, f_b, p_b, f_target):
        if int(f_b) == int(f_a):
            return self.reproject_point(f_a, f_target, p_a[0], p_a[1])
        wa = self.img_to_pitch(f_a, p_a[0], p_a[1])
        wb = self.img_to_pitch(f_b, p_b[0], p_b[1])
        if wa is None or wb is None:
            return None
        t = (float(f_target) - float(f_a)) / (float(f_b) - float(f_a))
        wx = wa[0] + t * (wb[0] - wa[0])
        wy = wa[1] + t * (wb[1] - wa[1])
        return self.pitch_to_img(f_target, wx, wy)

    def project_trail_points(self, pts, current_frame, frame_bounds=None):
        """Reproject historical trail points (frame_k, u_k, v_k) onto current_frame.

        Returns list of (frame_k, u, v, is_projected). Falls back cleanly to raw (u_k, v_k)
        when homography is missing, invalid, or degenerate for frame_k or current_frame.
        """
        out = []
        cur_valid = self.is_valid(current_frame)
        max_u = max_v = None
        if frame_bounds is not None:
            w_img, h_img = float(frame_bounds[0]), float(frame_bounds[1])
            max_u, max_v = w_img, h_img
        for k, uk, vk in pts:
            if cur_valid and self.is_valid(k):
                proj = self.reproject_point(k, current_frame, uk, vk)
                if proj is not None:
                    if frame_bounds is not None:
                        if (-max_u <= proj[0] <= 2.0 * max_u) and (-max_v <= proj[1] <= 2.0 * max_v):
                            out.append((k, proj[0], proj[1], True))
                            continue
                    else:
                        out.append((k, proj[0], proj[1], True))
                        continue
            out.append((k, float(uk), float(vk), False))
        return out


def load_homography(npz_path):
    """Load HomographySequence from a pitch_H.npz file."""
    data = np.load(npz_path)
    if "H_img_to_pitch_yd" in data:
        H = np.asarray(data["H_img_to_pitch_yd"], dtype=np.float64)
    elif "H_img_to_pitch_m" in data:
        H = np.asarray(data["H_img_to_pitch_m"], dtype=np.float64).copy()
        H[:, :2, :] *= METERS_TO_YARDS
    else:
        raise KeyError(f"{npz_path} missing H_img_to_pitch_yd and H_img_to_pitch_m")
    valid_mask = data["valid_mask"] if "valid_mask" in data else None
    return HomographySequence(H, valid_mask=valid_mask)
