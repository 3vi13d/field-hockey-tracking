#!/usr/bin/env python3
"""Physics-based ('common sense') ball track filter and short-gap interpolator.

Removes physically impossible single-frame and multi-frame false-positive teleports from a
per-frame ball track while preserving fast drives and home-ground recall, then optionally
interpolates short gaps between clean detections.

Rules:
  1. Max physical speed gate with trajectory-continuity lookahead:
     Walking forward from the last confirmed ball position (last_f, last_p), a detection whose
     implied speed exceeds max_speed (px/frame) is physically impossible. Before allowing a
     re-lock to a distant location, we check whether the original trajectory resumes within
     bounce_lookahead frames (if so, the distant excursion is a bounce-back false-positive
     cluster and is dropped cleanly).
  2. Multi-frame re-lock confirmation after a jump or long occlusion gap:
     To re-lock onto a distant new location (either after an impossible jump with no return
     to the old trajectory, or after a gap > gap_relock frames with displacement > relock_dist),
     require at least relock_min_frames spatially consistent detections (moving <= max_speed
     px/frame) within relock_max_gap frames, unless the detection sits at the very end of the
     sequence where no follow-up frame exists.
  3. Bounce-back spike rejection (post-pass):
     Any remaining 1..max_spike_len outlier run that deviates by > spike_dev px from the straight
     line between clean neighbours a and b (within spike_win frames and anchor speed <= max_speed)
     is dropped.
  4. Optional short-gap linear interpolation (--interp_max_gap > 0):
     Fills missing gaps of length <= interp_max_gap when the implied speed between clean bounding
     detections is <= interp_max_speed px/frame and both anchors meet --interp_min_conf.

CLI usage:
  python src/ball_physics_filter.py --inp ball_filtered.json --out ball_physics.json \
      [--max_speed 85.0] [--spike_dev 120.0] [--max_spike_len 3] [--interp_max_gap 6]
"""
import argparse
import json
import time
import numpy as np


def _infer_step(frames):
    if len(frames) < 2:
        return 1
    diffs = [b - a for a, b in zip(frames, frames[1:]) if b > a]
    return int(np.median(diffs)) if diffs else 1


def filter_speed_and_relock(track, max_speed=85.0, bounce_lookahead=15, relock_min_frames=2,
                            relock_max_gap=4, gap_relock=10, relock_dist=150.0, step=None):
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
            spd = float(np.hypot(np_[0] - cur_p[0], np_[1] - cur_p[1])) / max(df, 1)
            if spd <= max_speed:
                count += 1
                cur_f, cur_p = nf, np_
            j += 1
        return count >= relock_min_frames

    def old_traj_resumes(idx, last_f, last_p):
        """Return True if a detection within eff_bounce frames of last_f is physically consistent with last_p."""
        j = idx + 1
        while j < len(det):
            nf = det[j]
            df = nf - last_f
            if df > eff_bounce:
                break
            np_ = track[nf]
            dist = float(np.hypot(np_[0] - last_p[0], np_[1] - last_p[1]))
            if dist / max(df, 1) <= max_speed and dist <= 250.0:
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
        dist = float(np.hypot(p[0] - last_p[0], p[1] - last_p[1]))
        spd = dist / max(df, 1)

        if df <= eff_gap_relock and spd <= max_speed:
            out[f] = p
            last_f, last_p = f, p
        elif df > eff_gap_relock and dist <= relock_dist:
            out[f] = p
            last_f, last_p = f, p
        else:
            # Physically impossible jump or distant re-lock after gap.
            # If the original trajectory resumes shortly, this is a bounce-back false positive.
            if df <= eff_bounce and old_traj_resumes(idx, last_f, last_p):
                removed.append(f)
                continue
            if is_confirmed(idx):
                out[f] = p
                last_f, last_p = f, p
            else:
                removed.append(f)

    return out, sorted(removed)


def reject_bounce_spikes(track, max_spike_len=3, spike_dev=120.0, spike_win=15, max_speed=85.0):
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
                if run[0] - a <= spike_win and b - run[-1] <= spike_win:
                    pa, pb = out[a], out[b]
                    anchor_dist = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
                    anchor_spd = anchor_dist / max(b - a, 1)
                    if anchor_spd <= max_speed:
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


def interpolate_short_gaps(track, max_gap=6, max_speed=30.0, min_anchor_conf=0.0, frames=None):
    """Linearly interpolate missing gaps of length <= max_gap between clean bounding detections."""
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
        spd = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1])) / max(b - a, 1)
        if spd > max_speed:
            continue
        if min(pa[2], pb[2]) < min_anchor_conf:
            continue
        for f in range(a + step, b, step):
            t = (f - a) / (b - a)
            out[f] = (
                float(pa[0] + t * (pb[0] - pa[0])),
                float(pa[1] + t * (pb[1] - pa[1])),
                float(min(pa[2], pb[2])),
            )
            filled.append(f)
    return out, filled


def filter_ball_track(track, max_speed=85.0, bounce_lookahead=15, max_spike_len=3, spike_dev=120.0,
                      spike_win=15, relock_min_frames=2, relock_max_gap=4, gap_relock=10,
                      relock_dist=150.0, interp_max_gap=0, interp_max_speed=30.0,
                      interp_min_conf=0.0, frames=None):
    """Run max-speed + bounce-back + re-lock filter, spike post-pass, and optional short-gap interpolation."""
    frames = sorted(track) if frames is None else sorted(frames)
    step = _infer_step(frames)
    t1, rem_speed = filter_speed_and_relock(
        track,
        max_speed=max_speed,
        bounce_lookahead=bounce_lookahead,
        relock_min_frames=relock_min_frames,
        relock_max_gap=relock_max_gap,
        gap_relock=gap_relock,
        relock_dist=relock_dist,
        step=step,
    )
    t2, rem_spike = reject_bounce_spikes(
        t1,
        max_spike_len=max_spike_len,
        spike_dev=spike_dev,
        spike_win=max(spike_win, 3 * step),
        max_speed=max_speed,
    )
    t3, filled = interpolate_short_gaps(
        t2,
        max_gap=interp_max_gap,
        max_speed=interp_max_speed,
        min_anchor_conf=interp_min_conf,
        frames=frames,
    )
    stats = dict(
        n_input=sum(1 for f in frames if track.get(f) is not None),
        n_removed_speed=len(rem_speed),
        n_removed_spike=len(rem_spike),
        n_interpolated=len(filled),
        n_output=sum(1 for f in frames if t3.get(f) is not None),
        removed_speed_frames=rem_speed,
        removed_spike_frames=rem_spike,
    )
    return t3, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inp', required=True, help='input ball JSON ({"frames": [{"frame": i, "ball": [x, y] or null, "conf": c}]})')
    ap.add_argument('--out', required=True, help='output filtered ball JSON')
    ap.add_argument('--max_speed', type=float, default=85.0, help='max physical ball speed (px/frame)')
    ap.add_argument('--bounce_lookahead', type=int, default=15, help='frames to look ahead for old-trajectory resumption on a jump')
    ap.add_argument('--max_spike_len', type=int, default=3, help='max consecutive frames in a bounce-back spike')
    ap.add_argument('--spike_dev', type=float, default=120.0, help='min deviation (px) from anchor line to drop a bounce-back spike')
    ap.add_argument('--spike_win', type=int, default=15, help='max gap (frames) to clean anchor on each side of a spike')
    ap.add_argument('--relock_min_frames', type=int, default=2, help='consecutive consistent detections required to re-lock after a jump/gap')
    ap.add_argument('--relock_max_gap', type=int, default=4, help='max frame gap between detections during re-lock confirmation')
    ap.add_argument('--gap_relock', type=int, default=10, help='gap length (frames) after which distant jumps require re-lock confirmation')
    ap.add_argument('--relock_dist', type=float, default=150.0, help='distance (px) after gap_relock that triggers re-lock confirmation')
    ap.add_argument('--interp_max_gap', type=int, default=6, help='max missing gap (frames) to linearly interpolate (0 disables)')
    ap.add_argument('--interp_max_speed', type=float, default=30.0, help='max implied speed (px/frame) for short-gap interpolation')
    ap.add_argument('--interp_min_conf', type=float, default=0.0, help='min anchor confidence for short-gap interpolation')
    a = ap.parse_args()

    t0 = time.perf_counter()
    data = json.load(open(a.inp))
    raw_frames = data['frames']
    track = {}
    for d in raw_frames:
        f = int(d['frame'])
        b = d.get('ball')
        track[f] = (float(b[0]), float(b[1]), float(d.get('conf', 1.0))) if b else None

    out_track, stats = filter_ball_track(
        track,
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
    json.dump(out_obj, open(a.out, 'w'))
    print(f"{a.out}: in={stats['n_input']} speed_drop={stats['n_removed_speed']} "
          f"spike_drop={stats['n_removed_spike']} interp={stats['n_interpolated']} "
          f"out={stats['n_output']} ({stats['runtime_ms']:.2f} ms)")


if __name__ == '__main__':
    main()
