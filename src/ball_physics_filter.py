#!/usr/bin/env python3
"""Physics-based ('common sense') ball track filter and short-gap interpolator.

Removes physically impossible single-frame and multi-frame false-positive teleports from a
per-frame ball track while preserving fast drives and home-ground recall, then optionally
interpolates short gaps between clean detections.

When per-frame pitch homography (--homography pitch_H.npz) is provided, speed gates,
re-lock distances, bounce-spike deviations, and short-gap interpolation operate in pitch
yards/sec and pitch coordinates so camera pans and zooms do not reject real ball motion.
Falls back cleanly to screen-pixel coordinates whenever homography is absent or invalid.

CLI usage:
  python src/ball_physics_filter.py --inp ball_filtered.json --out ball_physics.json \
      [--homography pitch_H.npz] [--max_speed 85.0] [--max_pitch_speed 55.0] \
      [--spike_dev 120.0] [--max_spike_len 3] [--interp_max_gap 6]
"""
import argparse
import json
import time
import numpy as np
from ball_homography import load_homography
import safe_output


def _infer_step(frames):
    if len(frames) < 2:
        return 1
    diffs = [b - a for a, b in zip(frames, frames[1:]) if b > a]
    return int(np.median(diffs)) if diffs else 1


def filter_speed_and_relock(track, max_speed=85.0, bounce_lookahead=15, relock_min_frames=2,
                            relock_max_gap=4, gap_relock=10, relock_dist=150.0, step=None,
                            resume_dist_strict=80.0, homography=None, fps=29.97,
                            max_pitch_speed=55.0, relock_pitch_dist=8.0,
                            resume_dist_strict_yd=4.5, short_gap_guard=4):
    """Enforce max physical speed, reject bounce-back excursions, and require re-lock confirmation."""
    frames = sorted(track)
    if step is None:
        step = _infer_step(frames)
    eff_relock_gap = max(relock_max_gap, 2 * step)
    eff_bounce = max(bounce_lookahead, 3 * step)
    eff_gap_relock = max(gap_relock, 2 * step)

    det = [f for f in frames if track.get(f) is not None]
    out = {f: None for f in frames}
    removed = []
    if not det:
        return out, removed

    def pair_speed_ok(f1, p1, f2, p2):
        if homography is not None:
            spd_yd = homography.pitch_speed_yd_s(f1, p1, f2, p2, fps=fps)
            if spd_yd is not None:
                return spd_yd <= max_pitch_speed
        df = max(abs(f2 - f1), 1)
        return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1])) / df <= max_speed

    def pair_relock_close(f1, p1, f2, p2):
        if homography is not None:
            d_yd = homography.pitch_distance_yd(f1, p1, f2, p2)
            if d_yd is not None:
                return d_yd <= relock_pitch_dist
        return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1])) <= relock_dist

    def is_confirmed(idx):
        """Check if det[idx] starts a spatially consistent run of at least relock_min_frames detections."""
        if relock_min_frames <= 1:
            return True
        if idx == len(det) - 1:
            return True  # no follow-up frame exists at end of clip
        count = 1
        cur_f = det[idx]
        cur_p = track[cur_f]
        j = idx + 1
        while j < len(det) and count < relock_min_frames:
            nf = det[j]
            df = nf - cur_f
            if df > eff_relock_gap:
                break
            np_ = track[nf]
            if pair_speed_ok(cur_f, cur_p, nf, np_):
                count += 1
                cur_f, cur_p = nf, np_
            j += 1
        return count >= relock_min_frames

    def old_traj_resumes(idx, last_f, last_p, cand_f=None, cand_p=None, strict=False):
        """Return True if a detection within eff_bounce frames of last_f is physically consistent with last_p."""
        j = idx + 1
        while j < len(det):
            nf = det[j]
            df = nf - last_f
            if df > eff_bounce:
                break
            np_ = track[nf]
            if homography is not None:
                d_old_yd = homography.pitch_distance_yd(last_f, last_p, nf, np_)
                if d_old_yd is not None:
                    if strict and cand_p is not None and cand_f is not None:
                        d_new_yd = homography.pitch_distance_yd(cand_f, cand_p, nf, np_)
                        if d_new_yd is not None:
                            if d_old_yd < d_new_yd and d_old_yd <= resume_dist_strict_yd:
                                return True
                            j += 1
                            continue
                    else:
                        spd_yd = d_old_yd / (max(df, 1) / float(fps))
                        if spd_yd <= max_pitch_speed and d_old_yd <= 14.0:
                            return True
                        j += 1
                        continue
            dist = float(np.hypot(np_[0] - last_p[0], np_[1] - last_p[1]))
            if strict:
                d_new = float(np.hypot(np_[0] - cand_p[0], np_[1] - cand_p[1]))
                if dist < d_new and dist <= resume_dist_strict:
                    return True
            elif dist / max(df, 1) <= max_speed and dist <= 250.0:
                return True
            j += 1
        return False

    last_f = None
    last_p = None
    for idx, f in enumerate(det):
        p = track[f]
        if last_f is None:
            if is_confirmed(idx):
                out[f] = p
                last_f, last_p = f, p
            else:
                removed.append(f)
            continue

        df = f - last_f
        if df <= eff_gap_relock and pair_speed_ok(last_f, last_p, f, p):
            out[f] = p
            last_f, last_p = f, p
        elif df > eff_gap_relock and pair_relock_close(last_f, last_p, f, p):
            out[f] = p
            last_f, last_p = f, p
        else:
            distant_relock = df > eff_gap_relock and not pair_relock_close(last_f, last_p, f, p)
            if df <= eff_bounce and old_traj_resumes(idx, last_f, last_p, cand_f=f, cand_p=p, strict=distant_relock):
                removed.append(f)
                continue
            if short_gap_guard > 0 and df <= short_gap_guard:
                # Within a short gap an impossible-speed jump can only be a detection switch,
                # so never restart the track here; keep waiting for the old track.
                removed.append(f)
                continue
            if is_confirmed(idx):
                out[f] = p
                last_f, last_p = f, p
            else:
                removed.append(f)

    return out, sorted(removed)


def reject_bounce_spikes(track, max_spike_len=3, spike_dev=120.0, spike_win=15, max_speed=85.0,
                         wide_spike_win=35, wide_anchor_dist=60.0, wide_anchor_speed=5.0,
                         homography=None, fps=29.97, max_pitch_speed=55.0, spike_dev_yd=5.0,
                         wide_anchor_dist_yd=3.5, wide_anchor_speed_yd=3.5):
    """Post-pass: drop any remaining 1..max_spike_len outlier runs between clean neighbours."""
    out = dict(track)
    removed = []
    for run_len in range(1, max_spike_len + 1):
        changed = True
        while changed:
            changed = False
            fr = sorted(f for f, v in out.items() if v is not None)
            if len(fr) < run_len + 2:
                break
            i = 1
            while i + run_len < len(fr):
                a = fr[i - 1]
                b = fr[i + run_len]
                run = fr[i:i + run_len]
                pa, pb = out[a], out[b]

                use_pitch = False
                if homography is not None:
                    wa = homography.img_to_pitch(a, pa[0], pa[1])
                    wb = homography.img_to_pitch(b, pb[0], pb[1])
                    w_run = [homography.img_to_pitch(f, out[f][0], out[f][1]) for f in run] if (wa and wb) else []
                    if wa is not None and wb is not None and all(w is not None for w in w_run):
                        use_pitch = True

                if use_pitch:
                    anchor_dist_yd = float(np.hypot(wb[0] - wa[0], wb[1] - wa[1]))
                    anchor_spd_yd = anchor_dist_yd / (max(b - a, 1) / float(fps))
                    in_normal = (run[0] - a <= spike_win and b - run[-1] <= spike_win and anchor_spd_yd <= max_pitch_speed)
                    in_wide = (wide_spike_win > spike_win
                               and run[0] - a <= wide_spike_win and b - run[-1] <= wide_spike_win
                               and anchor_dist_yd <= wide_anchor_dist_yd and anchor_spd_yd <= wide_anchor_speed_yd)
                    if in_normal or in_wide:
                        devs_yd = []
                        for f, wf in zip(run, w_run):
                            t = (f - a) / (b - a)
                            ix = wa[0] + t * (wb[0] - wa[0])
                            iy = wa[1] + t * (wb[1] - wa[1])
                            devs_yd.append(float(np.hypot(wf[0] - ix, wf[1] - iy)))
                        if min(devs_yd) > spike_dev_yd and anchor_dist_yd < min(devs_yd):
                            for f in run:
                                out[f] = None
                                removed.append(f)
                            changed = True
                            break
                else:
                    anchor_dist = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
                    anchor_spd = anchor_dist / max(b - a, 1)
                    in_normal = (run[0] - a <= spike_win and b - run[-1] <= spike_win and anchor_spd <= max_speed)
                    in_wide = (wide_spike_win > spike_win
                               and run[0] - a <= wide_spike_win and b - run[-1] <= wide_spike_win
                               and anchor_dist <= wide_anchor_dist and anchor_spd <= wide_anchor_speed)
                    if in_normal or in_wide:
                        devs = []
                        for f in run:
                            p = out[f]
                            t = (f - a) / (b - a)
                            ix = pa[0] + t * (pb[0] - pa[0])
                            iy = pa[1] + t * (pb[1] - pa[1])
                            devs.append(float(np.hypot(p[0] - ix, p[1] - iy)))
                        if min(devs) > spike_dev and anchor_dist < min(devs):
                            for f in run:
                                out[f] = None
                                removed.append(f)
                            changed = True
                            break
                i += 1
    return out, sorted(set(removed))


def interpolate_short_gaps(track, max_gap=6, max_speed=30.0, min_anchor_conf=0.0, frames=None,
                           homography=None, fps=29.97, max_pitch_speed=35.0):
    """Interpolate missing gaps of length <= max_gap between clean bounding detections.

    When homography is provided and valid across the gap, interpolates linearly in pitch
    coordinates and re-projects onto each frame so interpolated positions stay on the turf
    during camera pans. Falls back to screen-space linear interpolation otherwise.
    """
    frames = sorted(track) if frames is None else sorted(frames)
    out = {f: track.get(f) for f in frames}
    filled = []
    if max_gap <= 0 or len(frames) < 2:
        return out, filled
    step = _infer_step(frames)
    det = [f for f in frames if out.get(f) is not None]
    for a, b in zip(det, det[1:]):
        gap = (b - a) // step - 1
        if gap <= 0 or gap > max_gap:
            continue
        pa, pb = out[a], out[b]
        if min(pa[2], pb[2]) < min_anchor_conf:
            continue

        gap_frames = list(range(a + step, b, step))
        used_pitch = False
        if homography is not None:
            spd_yd = homography.pitch_speed_yd_s(a, pa, b, pb, fps=fps)
            if spd_yd is not None:
                if spd_yd > max_pitch_speed:
                    continue
                pts = [homography.interpolate_point(a, pa, b, pb, f) for f in gap_frames]
                if all(pt is not None for pt in pts):
                    conf_v = float(min(pa[2], pb[2]))
                    for f, pt in zip(gap_frames, pts):
                        out[f] = (float(pt[0]), float(pt[1]), conf_v)
                        filled.append(f)
                    used_pitch = True
        if used_pitch:
            continue

        spd = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1])) / max(b - a, 1)
        if spd > max_speed:
            continue
        for f in gap_frames:
            t = (f - a) / (b - a)
            out[f] = (
                float(pa[0] + t * (pb[0] - pa[0])),
                float(pa[1] + t * (pb[1] - pa[1])),
                float(min(pa[2], pb[2])),
            )
            filled.append(f)
    return out, filled


def _point_in_poly(x, y, poly):
    """Ray-casting point-in-polygon test (pure Python/NumPy, no OpenCV dependency)."""
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def load_exclude_polygons(path):
    """Load exclusion polygons JSON: {"polygons": [[[x, y], ...], ...]}."""
    data = json.load(open(path))
    return data.get('polygons', [])


def apply_exclude_polygons(track, polygons):
    """Drop detections falling inside any exclusion polygon."""
    if not polygons:
        return dict(track), []
    out = {}
    removed = []
    for f, v in track.items():
        if v is not None and any(_point_in_poly(v[0], v[1], poly) for poly in polygons):
            out[f] = None
            removed.append(f)
        else:
            out[f] = v
    return out, sorted(removed)


def corroborate_isolated_anchors(track, candidates, frames=None, low_conf=0.17, high_conf=0.25,
                                 relock_max_gap=4, homography=None, fps=29.97,
                                 max_pitch_speed=40.0, max_pitch_dist=1.8,
                                 max_px_speed=55.0, max_px_dist=50.0, polygons=None):
    """Rescue isolated high-conf anchors when a tightly-gated low-conf neighbor corroborates them."""
    frames = sorted(track) if frames is None else sorted(frames)
    step = _infer_step(frames)
    eff_gap = max(relock_max_gap, 2 * step)
    out = dict(track)
    rescued = []
    polygons = polygons or []
    det_f = [f for f in frames if track.get(f) is not None]
    if not det_f or not candidates:
        return out, rescued

    def pair_ok(f1, p1, f2, p2, tight=False):
        df = max(abs(f2 - f1), 1)
        if homography is not None:
            spd = homography.pitch_speed_yd_s(f1, p1, f2, p2, fps=fps)
            d_yd = homography.pitch_distance_yd(f1, p1, f2, p2)
            if spd is not None and d_yd is not None:
                if tight:
                    return spd <= max_pitch_speed and d_yd <= max_pitch_dist
                return spd <= max_pitch_speed * 1.35
        dpx = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        if tight:
            return (dpx / df <= max_px_speed) and (dpx <= max_px_dist)
        return dpx / df <= max_px_speed * 1.5

    for idx, f in enumerate(det_f):
        p = track[f]
        has_hi = False
        for j in (idx - 1, idx + 1):
            if 0 <= j < len(det_f) and abs(det_f[j] - f) <= eff_gap:
                if pair_ok(f, p, det_f[j], track[det_f[j]], tight=False):
                    has_hi = True
                    break
        if has_hi:
            continue
        best = None
        for f2 in range(f - eff_gap, f + eff_gap + 1):
            if f2 == f or f2 not in out or out[f2] is not None:
                continue
            for x, y, cn in candidates.get(f2, []):
                if not (low_conf <= cn < high_conf):
                    continue
                if polygons and any(_point_in_poly(x, y, poly) for poly in polygons):
                    continue
                cand = (float(x), float(y), float(cn))
                if pair_ok(f, p, f2, cand, tight=True):
                    if best is None or cn > best[1][2]:
                        best = (f2, cand)
        if best is not None:
            out[best[0]] = best[1]
            rescued.append(best[0])
    return out, sorted(set(rescued))


def accept_low_conf_candidates(locked, candidates, frames=None, low_conf=0.12, high_conf=0.25,
                               interior_max_gap=15, interior_gate=30.0,
                               ext_steps=1, ext_gate=25.0, max_speed=85.0, polygons=None,
                               homography=None, fps=29.97, interior_gate_yd=1.0,
                               ext_gate_yd=1.0, max_pitch_speed=50.0, ext_min_hits=1):
    """Accept low-confidence ball candidates only when tightly consistent with a locked track.

    When homography is provided, interior interpolation and outward constant-velocity
    extension operate in pitch yards to remain robust across camera pans and zooms.
    """
    frames = sorted(locked) if frames is None else sorted(frames)
    step = _infer_step(frames)
    out = dict(locked)
    added = []
    polygons = polygons or []

    def valid_cands(f):
        out_c = []
        for x, y, cn in candidates.get(f, []):
            if not (low_conf <= cn < high_conf):
                continue
            if polygons and any(_point_in_poly(x, y, poly) for poly in polygons):
                continue
            out_c.append((float(x), float(y), float(cn)))
        return out_c

    def pick_best(f, pt, gate_px, gate_yd, ref_f=None, ref_p=None):
        cs = valid_cands(f)
        if not cs:
            return None
        best = None
        for x, y, cn in cs:
            if homography is not None and gate_yd is not None:
                d_yd = homography.pitch_distance_yd(f, pt, f, (x, y))
                if d_yd is not None:
                    if d_yd > gate_yd:
                        continue
                    if ref_f is not None and ref_p is not None:
                        spd = homography.pitch_speed_yd_s(ref_f, ref_p, f, (x, y), fps=fps)
                        if spd is not None and spd > max_pitch_speed:
                            continue
                    if best is None or d_yd < best[0]:
                        best = (d_yd, (x, y, cn))
                    continue
            dpx = float(np.hypot(x - pt[0], y - pt[1]))
            if dpx > gate_px:
                continue
            if ref_f is not None and ref_p is not None:
                if float(np.hypot(x - ref_p[0], y - ref_p[1])) / max(abs(f - ref_f), 1) > max_speed:
                    continue
            if best is None or dpx < best[0]:
                best = (dpx, (x, y, cn))
        return best[1] if best is not None else None

    det = [f for f in frames if out.get(f) is not None]
    for a, b in zip(det, det[1:]):
        gap = (b - a) // step - 1
        if gap <= 0 or gap > interior_max_gap:
            continue
        pa, pb = out[a], out[b]
        spd_yd = homography.pitch_speed_yd_s(a, pa, b, pb, fps=fps) if homography is not None else None
        if spd_yd is not None:
            if spd_yd > max_pitch_speed:
                continue
        elif float(np.hypot(pb[0] - pa[0], pb[1] - pa[1])) / max(b - a, 1) > max_speed:
            continue
        for f in range(a + step, b, step):
            pt = homography.interpolate_point(a, pa, b, pb, f) if homography is not None else None
            if pt is None:
                t = (f - a) / (b - a)
                pt = (pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1]))
            cand = pick_best(f, pt, interior_gate, interior_gate_yd)
            if cand is not None:
                out[f] = cand
                added.append(f)

    if ext_steps > 0:
        if ext_min_hits <= 1 and homography is None:
            # Exact legacy single-step pixel extension path
            for direction in (1, -1):
                for _ in range(ext_steps):
                    step_added = False
                    det = [f for f in frames if out.get(f) is not None]
                    for idx, f0 in enumerate(det):
                        fn = f0 + direction * step
                        if fn not in out or out[fn] is not None:
                            continue
                        p0 = out[f0]
                        vx = vy = 0.0
                        prev_idx = idx - direction
                        if 0 <= prev_idx < len(det):
                            fp = det[prev_idx]
                            df = f0 - fp
                            if 0 < abs(df) <= 2 * step:
                                pp = out[fp]
                                vx = (p0[0] - pp[0]) / df
                                vy = (p0[1] - pp[1]) / df
                                if float(np.hypot(vx, vy)) > max_speed:
                                    vx = vy = 0.0
                        px = p0[0] + vx * (direction * step)
                        py = p0[1] + vy * (direction * step)
                        cand = pick_best(fn, (px, py), ext_gate, None)
                        if cand is not None:
                            out[fn] = cand
                            added.append(fn)
                            step_added = True
                    if not step_added:
                        break
        else:
            # Pitch-space alpha-beta constant-velocity extension with min-hits confirmation
            det = [f for f in frames if out.get(f) is not None]
            for direction in (1, -1):
                for idx, anchor_f in enumerate(det):
                    if direction == 1 and idx + 1 < len(det) and det[idx + 1] - anchor_f <= step:
                        continue
                    if direction == -1 and idx > 0 and anchor_f - det[idx - 1] <= step:
                        continue
                    vx = vy = 0.0
                    use_p = False
                    prev_idx = idx - direction
                    if 0 <= prev_idx < len(det):
                        fp = det[prev_idx]
                        df = anchor_f - fp
                        if 0 < abs(df) <= 4 * step:
                            pp, p0 = out[fp], out[anchor_f]
                            if homography is not None:
                                w0 = homography.img_to_pitch(fp, pp[0], pp[1])
                                w1 = homography.img_to_pitch(anchor_f, p0[0], p0[1])
                                if w0 is not None and w1 is not None:
                                    vx = (w1[0] - w0[0]) / df
                                    vy = (w1[1] - w0[1]) / df
                                    if float(np.hypot(vx, vy)) * fps <= max_pitch_speed:
                                        use_p = True
                                    else:
                                        vx = vy = 0.0
                            if not use_p:
                                vx = (p0[0] - pp[0]) / df
                                vy = (p0[1] - pp[1]) / df
                                if float(np.hypot(vx, vy)) > max_speed:
                                    vx = vy = 0.0
                    last_f, last_p = anchor_f, out[anchor_f]
                    pending = {}
                    bridged = False
                    for s in range(1, ext_steps + 1):
                        cf = anchor_f + direction * s * step
                        if cf not in out:
                            break
                        if out[cf] is not None:
                            bridged = True
                            break
                        df = cf - last_f
                        damp = 0.88 ** abs(df)
                        pt = None
                        if use_p and homography is not None:
                            w0 = homography.img_to_pitch(last_f, last_p[0], last_p[1])
                            if w0 is not None:
                                pt = homography.pitch_to_img(cf, w0[0] + vx * df * damp, w0[1] + vy * df * damp)
                        if pt is None:
                            pt = (last_p[0] + vx * df * damp, last_p[1] + vy * df * damp)
                        cand = pick_best(cf, pt, ext_gate, ext_gate_yd, ref_f=last_f, ref_p=last_p)
                        if cand is None:
                            break
                        if homography is not None:
                            w0 = homography.img_to_pitch(last_f, last_p[0], last_p[1])
                            w1 = homography.img_to_pitch(cf, cand[0], cand[1])
                            if w0 is not None and w1 is not None:
                                vx = 0.5 * vx + 0.5 * (w1[0] - w0[0]) / df
                                vy = 0.5 * vy + 0.5 * (w1[1] - w0[1]) / df
                                use_p = True
                        last_f, last_p = cf, cand
                        pending[cf] = cand
                    if len(pending) >= ext_min_hits or (bridged and len(pending) >= 1):
                        for pf, pv in pending.items():
                            out[pf] = pv
                            added.append(pf)

    return out, sorted(set(added))


def filter_ball_track(track, max_speed=85.0, bounce_lookahead=15, max_spike_len=3, spike_dev=120.0,
                      spike_win=15, relock_min_frames=2, relock_max_gap=4, gap_relock=10,
                      relock_dist=150.0, interp_max_gap=0, interp_max_speed=30.0,
                      interp_min_conf=0.0, exclude_polygons=None, low_conf_candidates=None,
                      low_conf=0.12, high_conf=0.25, low_conf_max_gap=15, low_conf_gate=30.0,
                      low_conf_ext_steps=1, low_conf_ext_gate=25.0, frames=None,
                      homography=None, fps=29.97, max_pitch_speed=55.0,
                      relock_pitch_dist=8.0, spike_dev_yd=5.0, interp_max_pitch_speed=35.0,
                      low_conf_gate_yd=1.0, low_conf_ext_min_hits=1,
                      corroborate_singletons=False, short_gap_guard=4):
    """Run optional polygon exclusion, physics filter, optional low-conf recovery, and short-gap interpolation."""
    frames = sorted(track) if frames is None else sorted(frames)
    step = _infer_step(frames)
    t0_track, rem_poly = apply_exclude_polygons(track, exclude_polygons)
    if corroborate_singletons and low_conf_candidates:
        t0_track, _ = corroborate_isolated_anchors(
            t0_track,
            low_conf_candidates,
            frames=frames,
            low_conf=low_conf,
            high_conf=high_conf,
            relock_max_gap=relock_max_gap,
            homography=homography,
            fps=fps,
            max_pitch_speed=min(max_pitch_speed, 40.0),
            polygons=exclude_polygons,
        )
    t1, rem_speed = filter_speed_and_relock(
        t0_track,
        max_speed=max_speed,
        bounce_lookahead=bounce_lookahead,
        relock_min_frames=relock_min_frames,
        relock_max_gap=relock_max_gap,
        gap_relock=gap_relock,
        relock_dist=relock_dist,
        step=step,
        homography=homography,
        fps=fps,
        max_pitch_speed=max_pitch_speed,
        relock_pitch_dist=relock_pitch_dist,
        short_gap_guard=short_gap_guard,
    )
    t2, rem_spike = reject_bounce_spikes(
        t1,
        max_spike_len=max_spike_len,
        spike_dev=spike_dev,
        spike_win=max(spike_win, 3 * step),
        max_speed=max_speed,
        homography=homography,
        fps=fps,
        max_pitch_speed=max_pitch_speed,
        spike_dev_yd=spike_dev_yd,
    )
    low_added = []
    if low_conf_candidates:
        t2, low_added = accept_low_conf_candidates(
            t2,
            low_conf_candidates,
            frames=frames,
            low_conf=low_conf,
            high_conf=high_conf,
            interior_max_gap=low_conf_max_gap,
            interior_gate=low_conf_gate,
            ext_steps=low_conf_ext_steps,
            ext_gate=low_conf_ext_gate,
            max_speed=max_speed,
            polygons=exclude_polygons,
            homography=homography,
            fps=fps,
            interior_gate_yd=low_conf_gate_yd,
            ext_gate_yd=low_conf_gate_yd,
            max_pitch_speed=max_pitch_speed,
            ext_min_hits=low_conf_ext_min_hits,
        )
        t2, rem_spike2 = reject_bounce_spikes(
            t2,
            max_spike_len=max_spike_len,
            spike_dev=spike_dev,
            spike_win=max(spike_win, 3 * step),
            max_speed=max_speed,
            homography=homography,
            fps=fps,
            max_pitch_speed=max_pitch_speed,
            spike_dev_yd=spike_dev_yd,
        )
        rem_spike = sorted(set(rem_spike) | set(rem_spike2))
    t3, filled = interpolate_short_gaps(
        t2,
        max_gap=interp_max_gap,
        max_speed=interp_max_speed,
        min_anchor_conf=interp_min_conf,
        frames=frames,
        homography=homography,
        fps=fps,
        max_pitch_speed=interp_max_pitch_speed,
    )
    stats = dict(
        n_input=sum(1 for f in frames if track.get(f) is not None),
        n_removed_poly=len(rem_poly),
        n_removed_speed=len(rem_speed),
        n_removed_spike=len(rem_spike),
        n_low_conf_recovered=len(low_added),
        n_interpolated=len(filled),
        n_output=sum(1 for f in frames if t3.get(f) is not None),
        removed_poly_frames=rem_poly,
        removed_speed_frames=rem_speed,
        removed_spike_frames=rem_spike,
        homography_used=homography is not None,
    )
    return t3, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inp', required=True, help='input ball JSON {"frames": [{"frame": i, "ball": [x,y]|null, "conf": c}]}')
    ap.add_argument('--out', required=True, help='output filtered ball JSON')
    ap.add_argument('--homography', default=None, help='optional pitch_H.npz for pitch-space speed and interpolation')
    ap.add_argument('--fps', type=float, default=29.97, help='video frame rate for pitch-space speed (yd/s)')
    ap.add_argument('--max_speed', type=float, default=85.0, help='max physical ball speed fallback (px/frame)')
    ap.add_argument('--max_pitch_speed', type=float, default=55.0, help='max physical ball speed on pitch (yd/s)')
    ap.add_argument('--bounce_lookahead', type=int, default=15, help='frames to look ahead for original trajectory return')
    ap.add_argument('--max_spike_len', type=int, default=3, help='max consecutive outlier frames for bounce-back rejection')
    ap.add_argument('--spike_dev', type=float, default=120.0, help='min deviation (px) from anchor line for spike rejection')
    ap.add_argument('--spike_dev_yd', type=float, default=5.0, help='min deviation (yd) from anchor line when homography is available')
    ap.add_argument('--spike_win', type=int, default=15, help='max frame distance from spike edge to clean anchor')
    ap.add_argument('--relock_min_frames', type=int, default=2, help='consistent detections required to confirm re-lock')
    ap.add_argument('--relock_max_gap', type=int, default=4, help='max frame gap between detections during re-lock confirmation')
    ap.add_argument('--gap_relock', type=int, default=10, help='gap length (frames) after which distant jumps require re-lock confirmation')
    ap.add_argument('--relock_dist', type=float, default=150.0, help='distance (px) after gap_relock that triggers re-lock confirmation')
    ap.add_argument('--relock_pitch_dist', type=float, default=8.0, help='distance (yd) after gap_relock when homography is available')
    ap.add_argument('--interp_max_gap', type=int, default=6, help='max missing gap (frames) to linearly interpolate (0 disables)')
    ap.add_argument('--interp_max_speed', type=float, default=30.0, help='max implied speed (px/frame) for short-gap interpolation')
    ap.add_argument('--interp_max_pitch_speed', type=float, default=35.0, help='max implied pitch speed (yd/s) for short-gap interpolation')
    ap.add_argument('--interp_min_conf', type=float, default=0.0, help='min anchor confidence for short-gap interpolation')
    ap.add_argument('--exclude_poly', default=None, help='JSON file with static exclusion polygons (e.g. scoreboard)')
    ap.add_argument('--low_conf_cands', default=None, help='optional JSON {"frames": [{"frame": i, "cands": [[x,y,conf], ...]}]}')
    ap.add_argument('--low_conf', type=float, default=0.12, help='min confidence for trajectory-gated low-conf recovery')
    ap.add_argument('--low_conf_gate', type=float, default=30.0, help='spatial gate (px) for interior low-conf recovery')
    ap.add_argument('--low_conf_gate_yd', type=float, default=1.0, help='spatial gate (yd) for homography-aware low-conf recovery')
    ap.add_argument('--low_conf_ext_steps', type=int, default=1, help='outward extension steps for low-conf recovery')
    ap.add_argument('--low_conf_ext_min_hits', type=int, default=1, help='min hits required to commit outward low-conf extension')
    ap.add_argument('--short_gap_guard', type=int, default=4, help='reject impossible-speed restarts within this many frames of the last accepted detection (0 disables)')
    ap.add_argument('--corroborate_singletons', action='store_true', help='corroborate isolated high-conf anchors with tight low-conf neighbors')
    safe_output.add_cli_args(ap)
    a = ap.parse_args()
    safe_output.configure_cli(a, [getattr(a, 'out', None)])

    t0 = time.perf_counter()
    data = json.load(open(a.inp))
    raw_frames = data['frames']
    track = {}
    for d in raw_frames:
        f = int(d['frame'])
        b = d.get('ball')
        track[f] = (float(b[0]), float(b[1]), float(d.get('conf', 1.0))) if b else None

    polygons = load_exclude_polygons(a.exclude_poly) if a.exclude_poly else None
    homography = load_homography(a.homography) if a.homography else None
    low_cands = None
    if a.low_conf_cands:
        lc_data = json.load(open(a.low_conf_cands))
        low_cands = {int(d['frame']): [tuple(c) for c in d.get('cands', [])] for d in lc_data.get('frames', [])}

    out_track, stats = filter_ball_track(
        track,
        exclude_polygons=polygons,
        low_conf_candidates=low_cands,
        low_conf=a.low_conf,
        low_conf_gate=a.low_conf_gate,
        low_conf_gate_yd=a.low_conf_gate_yd,
        low_conf_ext_steps=a.low_conf_ext_steps,
        low_conf_ext_min_hits=a.low_conf_ext_min_hits,
        corroborate_singletons=a.corroborate_singletons,
        max_speed=a.max_speed,
        bounce_lookahead=a.bounce_lookahead,
        max_spike_len=a.max_spike_len,
        spike_dev=a.spike_dev,
        spike_win=a.spike_win,
        relock_min_frames=a.relock_min_frames,
        relock_max_gap=a.relock_max_gap,
        gap_relock=a.gap_relock,
        relock_dist=a.relock_dist,
        interp_max_gap=a.interp_max_gap,
        interp_max_speed=a.interp_max_speed,
        interp_min_conf=a.interp_min_conf,
        homography=homography,
        fps=a.fps,
        max_pitch_speed=a.max_pitch_speed,
        relock_pitch_dist=a.relock_pitch_dist,
        spike_dev_yd=a.spike_dev_yd,
        interp_max_pitch_speed=a.interp_max_pitch_speed,
        short_gap_guard=a.short_gap_guard,
    )
    interp_set = set(f for f in out_track if out_track[f] is not None and track.get(f) is None)
    out_frames = []
    for d in raw_frames:
        f = int(d['frame'])
        v = out_track.get(f)
        if v is None:
            out_frames.append(dict(frame=f, ball=None, conf=0.0))
        else:
            row = dict(frame=f, ball=[round(v[0], 1), round(v[1], 1)], conf=round(v[2], 3))
            if f in interp_set:
                row['interpolated'] = True
            out_frames.append(row)

    el = time.perf_counter() - t0
    stats['runtime_ms'] = round(el * 1000.0, 2)
    out_obj = dict(data)
    out_obj['frames'] = out_frames
    out_obj['physics_filter'] = stats
    json.dump(out_obj, safe_output.cli_open(a.out, 'w'))
    print(f"{a.out}: in={stats['n_input']} speed_drop={stats['n_removed_speed']} "
          f"spike_drop={stats['n_removed_spike']} interp={stats['n_interpolated']} "
          f"out={stats['n_output']} ({stats['runtime_ms']:.2f} ms)")


if __name__ == '__main__':
    main()
