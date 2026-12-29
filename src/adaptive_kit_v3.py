#!/usr/bin/env python3
"""Adaptive per-game kit classifier v3.3: 3-band (jersey + shorts/skirt + socks) discriminative
kit model, explicit umpire/gk roles (neon yellow / neon pink-red officials and teal-cyan / dark-smock
goalkeepers, strictly far from both outfield team centroids, with optional pitch-homography near-goal
gating), and general mid-track team-flip + non-team-flip splitting.

Input should be the on-field tracks from pitch_mask.py, so off-field objects do not take part in the clustering.

python adaptive_kit_v3.py --tracks tracks_onfield.json --video clip.mp4 --out teams_v3.json \
    --out_tracks tracks_v3split.json --out_teams_split teams_v3split.json [--homography pitch_H.npz]
"""
import argparse, json, time, collections
import cv2, numpy as np
from sklearn.cluster import KMeans
import safe_output

NON_TEAM_LABELS = ('other', 'umpire', 'gk')
BAND_NAMES = ('up', 'mid', 'sock')


def is_dark_gk_color(up3, sat, cent_dark, cent_light, is_far,
                     dark_team_min_chroma=10.0, dark_gk_dl=40.0,
                     dark_gk_max_chroma=12.0, dark_gk_max_sat=30.0,
                     dark_gk_dark_l=78.0):
    """Detect black/charcoal-smock goalkeepers when the dark outfield team wears a chromatic kit."""
    if not is_far or np.isnan(up3).any():
        return False
    if float(np.hypot(cent_dark[1], cent_dark[2])) < dark_team_min_chroma:
        return False
    L, a_val, b_val = float(up3[0]), float(up3[1]), float(up3[2])
    chroma = float(np.hypot(a_val, b_val))
    if L >= float(cent_light[0]) - dark_gk_dl:
        return False
    if chroma > dark_gk_max_chroma:
        return False
    sat_ok = (not np.isnan(sat)) and float(sat) <= dark_gk_max_sat
    very_dark = L <= dark_gk_dark_l
    return bool(sat_ok or very_dark)


def unmasked_upper_lab_median(lab_crop):
    """Median Lab (L, a*, b*) of the upper-torso band of a Lab crop, WITHOUT the turf mask.

    The turf mask removes olive/forest-green pixels (hue 30..95), so a dark olive goalkeeper smock
    loses much of its own colour in the masked features. The unmasked median keeps it.
    """
    if lab_crop is None or lab_crop.size == 0:
        return [np.nan] * 3
    h, w = lab_crop.shape[:2]
    y0, y1 = int(0.15 * h), max(int(0.15 * h) + 1, int(0.45 * h))
    x0, x1 = int(0.25 * w), max(int(0.25 * w) + 1, int(0.75 * w))
    px = lab_crop[y0:y1, x0:x1].reshape(-1, 3).astype(float)
    if len(px) == 0:
        return [np.nan] * 3
    return [float(np.median(px[:, 0])), float(np.median(px[:, 1])) - 128.0, float(np.median(px[:, 2])) - 128.0]


def extract_box_unmasked_upper_lab(frame, bbox):
    """Standalone unmasked upper-torso Lab median for one box (converts the crop to Lab itself)."""
    x1, y1, x2, y2 = [int(round(z)) for z in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    c = frame[y1:y2, x1:x2]
    if c.size == 0 or c.shape[0] < 6 or c.shape[1] < 4:
        return [np.nan] * 3
    return unmasked_upper_lab_median(cv2.cvtColor(c, cv2.COLOR_BGR2Lab))

def is_olive_gk_color(up_unmasked, cent_dark,
                      olive_max_l=125.0, olive_max_a=1.5, olive_min_b=-12.0, olive_max_b=1.5,
                      olive_dark_team_a_gap=4.0, dark_team_min_chroma=10.0):
    """Detect dark olive / forest-green / teal-grey goalkeeper smocks from the unmasked upper torso.

    Goalkeepers cannot wear either outfield colour. When the dark outfield team wears blue, its torso
    sits on the red side of the a* axis (positive a*). An olive/green smock sits on the green side
    (a* <= 0) with b* near neutral, so it is separated by a* <= olive_max_a and
    olive_min_b <= b* <= olive_max_b, and it must be darker than a light kit.
    Shadowed blue outfielders keep a yellow-leaning b* (> olive_max_b) or a positive a*.
    Callers must also confirm the track is near a goal (goalkeepers never play midfield).
    """
    if up_unmasked is None:
        return False
    u = np.asarray(up_unmasked, float)
    if u.shape[0] < 3 or np.isnan(u[:3]).any():
        return False
    if float(np.hypot(cent_dark[1], cent_dark[2])) < dark_team_min_chroma:
        return False
    L, a_val, b_val = float(u[0]), float(u[1]), float(u[2])
    if L > olive_max_l:
        return False
    if a_val > olive_max_a or a_val > float(cent_dark[1]) - olive_dark_team_a_gap:
        return False
    if b_val < olive_min_b or b_val > olive_max_b:
        return False
    return True


def near_goal_status(pitch_xy, goal_margin_yd=18.0, pitch_len_yd=100.0, pitch_wid_yd=60.0,
                     min_valid_pts=3, min_near_share=0.5):
    """Return True/False if homography positions confirm near a goal / not near a goal, or None if unconfirmed.

    Near a goal means median x within goal_margin_yd of either goal line and at least min_near_share of
    valid positions inside that zone. None means no usable homography positions.
    """
    if not pitch_xy:
        return None
    valid = []
    for pt in pitch_xy:
        if pt is None or len(pt) < 2:
            continue
        x, y = float(pt[0]), float(pt[1])
        if np.isfinite(x) and np.isfinite(y) and -5.0 <= x <= pitch_len_yd + 5.0 and -5.0 <= y <= pitch_wid_yd + 5.0:
            valid.append(x)
    req = min(min_valid_pts, len(pitch_xy))
    if len(valid) < req or len(valid) < 0.25 * len(pitch_xy):
        return None
    xs = np.array(valid)
    near = (xs <= goal_margin_yd) | (xs >= pitch_len_yd - goal_margin_yd)
    x_med = float(np.median(xs))
    med_near = (x_med <= goal_margin_yd or x_med >= pitch_len_yd - goal_margin_yd)
    return bool(med_near and float(np.mean(near)) >= min_near_share)


def is_white_jersey_with_dark_overlay(white_frac, sat, cent_dark, cent_light,
                                      min_white_frac=0.15, max_sat=45.0,
                                      light_team_min_l=180.0, light_team_max_chroma=12.0,
                                      dark_team_min_chroma=10.0):
    """Detect light/white-jersey players whose median torso L is pulled down by a dark number, stick, or shadow.

    Active only when the light outfield team wears a bright achromatic kit and the dark team is chromatic.
    """
    if np.isnan(white_frac):
        return False
    if float(cent_light[0]) < light_team_min_l:
        return False
    if float(np.hypot(cent_light[1], cent_light[2])) > light_team_max_chroma:
        return False
    if float(np.hypot(cent_dark[1], cent_dark[2])) < dark_team_min_chroma:
        return False
    if float(white_frac) < min_white_frac:
        return False
    if (not np.isnan(sat)) and float(sat) > max_sat:
        return False
    return True


def _region_lab_median(lab_img, mask_ok, y0, y1, x0, x1, min_frac=0.15, min_px=5):
    c = lab_img[y0:y1, x0:x1]
    m = mask_ok[y0:y1, x0:x1]
    if c.size == 0 or m.sum() < max(min_px, min_frac * m.size):
        return [np.nan, np.nan, np.nan], None
    px = c[m].astype(float)
    return [
        float(np.median(px[:, 0])),
        float(np.median(px[:, 1])) - 128.0,
        float(np.median(px[:, 2])) - 128.0,
    ], px


def extract_box_3band_features(frame, bbox, return_unmasked=False):
    """Extract grass-masked 3-band Lab medians (upper jersey, mid shorts/skirt, lower socks/shins)
    plus upper-torso HSV hue, saturation, and neutral-white pixel share.

    Returns 12 floats: [up_L, up_a, up_b, mid_L, mid_a, mid_b, sock_L, sock_a, sock_b, hue, sat, white_frac].
    """
    x1, y1, x2, y2 = [int(round(z)) for z in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    c = frame[y1:y2, x1:x2]
    if c.size == 0 or c.shape[0] < 6 or c.shape[1] < 4:
        return ([np.nan] * 12, [np.nan] * 3) if return_unmasked else [np.nan] * 12
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 40, 30), (95, 255, 255))
    green = cv2.dilate(green, np.ones((3, 3), np.uint8))
    ok = green == 0
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2Lab)
    h, w = c.shape[:2]

    y_u0, y_u1 = int(0.15 * h), max(int(0.15 * h) + 1, int(0.45 * h))
    y_m0, y_m1 = int(0.48 * h), max(int(0.48 * h) + 1, int(0.68 * h))
    y_s0, y_s1 = int(0.70 * h), max(int(0.70 * h) + 1, int(0.88 * h))
    x_0, x_1 = int(0.25 * w), max(int(0.25 * w) + 1, int(0.75 * w))
    xs_0, xs_1 = int(0.20 * w), max(int(0.20 * w) + 1, int(0.80 * w))

    up, up_px = _region_lab_median(lab, ok, y_u0, y_u1, x_0, x_1, min_frac=0.15, min_px=4)
    mid, _ = _region_lab_median(lab, ok, y_m0, y_m1, x_0, x_1, min_frac=0.15, min_px=4)
    sock, _ = _region_lab_median(lab, ok, y_s0, y_s1, xs_0, xs_1, min_frac=0.10, min_px=5)

    if up_px is None:
        white_frac = np.nan
    else:
        up_chroma = np.hypot(up_px[:, 1] - 128.0, up_px[:, 2] - 128.0)
        white_frac = float(np.mean((up_px[:, 0] >= 195.0) & (up_chroma <= 7.5)))

    hs = hsv[y_u0:y_u1, x_0:x_1]
    hs_ok = ok[y_u0:y_u1, x_0:x_1]
    if hs.size == 0 or hs_ok.sum() < 0.15 * hs_ok.size:
        hue_sat = [np.nan, np.nan]
    else:
        px = hs[hs_ok].astype(float)
        chrom = px[px[:, 1] > 40]
        hue_sat = [float(np.median(chrom[:, 0])) if len(chrom) > 5 else np.nan, float(np.median(px[:, 1]))]

    out = up + mid + sock + hue_sat + [white_frac]
    if return_unmasked:
        # Reuse the Lab crop already computed above (no second BGR->Lab conversion).
        return out, unmasked_upper_lab_median(lab)
    return out


def fit_3band_kit_model(band_feats, cluster_labels, inlier_masks, track_weights, dark_cluster,
                        box_band_obs=None, min_band_sep=0.8, max_mid_weight=0.30,
                        max_sock_weight=0.65, std_floor=6.0,
                        lower_weight_scale=1.0, sock_weight_scale=1.0):
    """Learn per-match 3-band team prototypes ('A'=dark, 'B'=light) and adaptive band weights.

    When box_band_obs is supplied ({band: {'A': (M_A, 3), 'B': (M_B, 3)}}), pooled within-team std
    is computed at observation (frame) level so frame-to-frame noise in shorts/socks is reflected
    in each band's Fisher separation and adaptive weight.
    """
    def _wmean(P, w):
        return (P * w[:, None]).sum(0) / max(float(w.sum()), 1e-9)

    def _wvar(P, w, mean):
        diff = P - mean[None, :]
        return ((diff ** 2) * w[:, None]).sum(0) / max(float(w.sum()), 1e-9)

    team_of_c = {dark_cluster: 'A', 1 - dark_cluster: 'B'}
    cent = {}
    sd = {}
    sep = {}
    axis = {}
    midpt = {}

    for b in BAND_NAMES:
        B = np.asarray(band_feats[b], dtype=float)
        cent[b] = {}
        vars_ab = {}
        valid_both = True
        for c in (0, 1):
            tname = team_of_c[c]
            m = np.asarray(inlier_masks[c], dtype=bool) & (~np.isnan(B).any(axis=1))
            if int(m.sum()) < 2:
                m = (np.asarray(cluster_labels) == c) & (~np.isnan(B).any(axis=1))
            if int(m.sum()) < 1:
                valid_both = False
                break
            w = np.asarray(track_weights[m], dtype=float)
            mu_c = _wmean(B[m], w)
            cent[b][tname] = mu_c
            if box_band_obs is not None and b in box_band_obs and len(box_band_obs[b].get(tname, ())) >= 5:
                arr = np.asarray(box_band_obs[b][tname], dtype=float)
                vars_ab[tname] = np.var(arr, axis=0)
            else:
                vars_ab[tname] = _wvar(B[m], w, mu_c) if int(m.sum()) >= 2 else np.full(3, std_floor ** 2)
        if not valid_both:
            cent[b] = {'A': np.zeros(3), 'B': np.zeros(3)}
            sd[b] = np.full(3, std_floor)
            sep[b] = 0.0
            axis[b] = np.zeros(3)
            midpt[b] = np.zeros(3)
            continue
        pooled = np.sqrt(0.5 * (vars_ab['A'] + vars_ab['B']))
        sd[b] = np.maximum(pooled, std_floor)
        diff_z = (cent[b]['B'] - cent[b]['A']) / sd[b]
        sep_b = float(np.linalg.norm(diff_z))
        sep[b] = sep_b
        axis[b] = (diff_z / sep_b) if sep_b > 1e-6 else np.zeros(3)
        midpt[b] = 0.5 * (cent[b]['A'] + cent[b]['B'])

    ref_sep = max(sep['up'] - min_band_sep, 1.0)
    w_up = 1.0
    w_mid = float(np.clip((sep['mid'] - min_band_sep) / ref_sep, 0.0, max_mid_weight)) * float(lower_weight_scale)
    w_sock = float(np.clip((sep['sock'] - min_band_sep) / ref_sep, 0.0, max_sock_weight)) * float(sock_weight_scale)

    return dict(
        cent=cent,
        sd=sd,
        sep=sep,
        axis=axis,
        midpt=midpt,
        weights=dict(up=w_up, mid=w_mid, sock=w_sock),
    )


def score_3band_team(up3, mid3, sock3, model):
    """Compute bounded weighted 3-band team score using normalized Euclidean distance differences.

    Per band b:
      s_b = (d(x_b, A_b) - d(x_b, B_b)) / sep_b
    By the triangle inequality, s_b is strictly bounded in [-1.0, +1.0] (-1.0 at Team A's centroid,
    +1.0 at Team B's centroid, 0.0 when equidistant), and naturally shrinks toward 0 for off-axis
    outliers (such as sunlit kits passing through deep shadow) where both dA and dB are large.
    Missing (NaN) bands are skipped cleanly.

    Returns (score, margin, up_score, sock_score) where score < 0 favors 'A', score >= 0 favors 'B',
    margin = abs(score), and up_score/sock_score are individual band scores (0.0 if unavailable).
    """
    obs = dict(up=up3, mid=mid3, sock=sock3)
    w_sum = 0.0
    s_sum = 0.0
    up_score = 0.0
    sock_score = 0.0
    for b in BAND_NAMES:
        w = model['weights'][b]
        if w <= 0.0 or model['sep'][b] <= 1e-6:
            continue
        x = obs[b]
        if x is None or np.isnan(x).any():
            continue
        s = model['sd'][b]
        dAb = float(np.linalg.norm((x - model['cent'][b]['A']) / s))
        dBb = float(np.linalg.norm((x - model['cent'][b]['B']) / s))
        sb = (dAb - dBb) / model['sep'][b]
        s_sum += w * sb
        w_sum += w
        if b == 'up':
            up_score = sb
        elif b == 'sock':
            sock_score = sb
    if w_sum <= 1e-9:
        return 0.0, 0.0, 0.0, 0.0
    score = s_sum / w_sum
    return float(score), float(abs(score)), float(up_score), float(sock_score)


def classify_non_team_role(kind, pitch_xy=None, goal_margin_yd=18.0,
                           pitch_len_yd=100.0, pitch_wid_yd=60.0, min_valid_pts=3):
    """Split a non-team track/segment into 'umpire', 'gk', or fallback 'other'.

    Domain rules:
    - Goalkeepers are only allowed near their goals (x <= goal_margin_yd or x >= pitch_len_yd - goal_margin_yd).
    - Bright high-chroma official tops (pink/red, yellow) are umpires even when standing near the circle.
    - When homography is valid for the track, midfield non-team tracks are always 'umpire'.
    - When homography is absent or drifted, fall back to colour/kit cue ('pink'/'yellow' -> 'umpire',
      'goalkeeper'/'dark_gk' -> 'gk', else 'other').
    """
    valid = []
    if pitch_xy:
        for pt in pitch_xy:
            if pt is None or len(pt) < 2:
                continue
            x, y = float(pt[0]), float(pt[1])
            if np.isfinite(x) and np.isfinite(y) and -5.0 <= x <= pitch_len_yd + 5.0 and -5.0 <= y <= pitch_wid_yd + 5.0:
                valid.append((x, y))
        req = min(min_valid_pts, len(pitch_xy))
        if len(valid) >= req and len(valid) >= 0.25 * len(pitch_xy):
            if kind in ('pink', 'yellow'):
                return 'umpire'
            x_med = float(np.median([p[0] for p in valid]))
            y_med = float(np.median([p[1] for p in valid]))
            near_goal = (x_med <= goal_margin_yd or x_med >= pitch_len_yd - goal_margin_yd) and (-5.0 <= y_med <= pitch_wid_yd + 5.0)
            return 'gk' if near_goal else 'umpire'

    if kind in ('pink', 'yellow'):
        return 'umpire'
    if kind in ('goalkeeper', 'dark_gk'):
        return 'gk'
    return 'other'


def project_footpoints(o_seg, frames_list, H_yd):
    """Project segment box footpoints ((x1+x2)/2, y2) to pitch yards via per-frame homographies."""
    if H_yd is None:
        return None
    pts = []
    n_h = len(H_yd)
    for x in o_seg:
        fi = x[0]
        if fi < 0 or fi >= n_h:
            continue
        H = H_yd[fi]
        if np.isnan(H).any():
            continue
        b = frames_list[fi]['tracks'][x[1]]['bbox']
        cx = 0.5 * (b[0] + b[2])
        cy = b[3]
        p = H @ np.array([cx, cy, 1.0], dtype=float)
        if abs(p[2]) > 1e-9:
            pts.append((float(p[0] / p[2]), float(p[1] / p[2])))
    return pts


def suppress_other_sandwiches(long_runs, sandwich_min_run=50):
    """Merge short A->other->A, B->other->B, or other->T->other sandwiches back into surrounding class."""
    if len(long_runs) < 3 or sandwich_min_run <= 0:
        return long_runs
    changed = True
    runs = [list(r) for r in long_runs]
    while changed and len(runs) >= 3:
        changed = False
        out = []
        idx = 0
        while idx < len(runs):
            if (0 < idx < len(runs) - 1
                    and out[-1][0] == runs[idx + 1][0]
                    and runs[idx][0] != out[-1][0]
                    and (runs[idx][0] == 2 or out[-1][0] == 2)
                    and (runs[idx][2] - runs[idx][1] + 1) < sandwich_min_run):
                out[-1][2] = runs[idx + 1][2]
                idx += 2
                changed = True
            else:
                out.append(list(runs[idx]))
                idx += 1
        runs = out
    return runs



def has_crossing_or_jump(o, c_pos, by_frame, tid, window=20, max_dist_h=0.50,
                         min_iou=0.12, min_gap=3, jump_h=0.50):
    """True if a candidate A <-> B split at observation index c_pos coincides with a physical
    track-switch mechanism: another track nearby/overlapping within +-window frames, a frame gap
    >= min_gap, or a sudden bbox center jump >= jump_h * box_height.

    Prevents isolated players walking through tree shadows or uneven lighting from being falsely
    split into opposite teams when no other player is nearby.
    """
    if c_pos <= 0 or c_pos >= len(o):
        return False
    cut_frame = int(o[c_pos][0])
    lo_idx = max(0, c_pos - window)
    hi_idx = min(len(o) - 1, c_pos + window)

    # 1. Check for frame gap or sudden center jump near the cut
    for q in range(max(1, c_pos - 5), min(len(o), c_pos + 6)):
        f0, j0 = o[q - 1][0], o[q - 1][1]
        f1, j1 = o[q][0], o[q][1]
        if f1 - f0 >= min_gap:
            return True
        tr0 = by_frame.get(f0, [])
        tr1 = by_frame.get(f1, [])
        if j0 < len(tr0) and j1 < len(tr1):
            b0, b1 = tr0[j0]['bbox'], tr1[j1]['bbox']
            h = max(1.0, 0.5 * ((b0[3] - b0[1]) + (b1[3] - b1[1])))
            dc = float(np.hypot(0.5 * (b1[0] + b1[2]) - 0.5 * (b0[0] + b0[2]),
                                0.5 * (b1[1] + b1[3]) - 0.5 * (b0[1] + b0[3])))
            if dc >= jump_h * h:
                return True

    # 2. Check for another track nearby or overlapping within +-window frames of cut_frame
    for q in range(lo_idx, hi_idx + 1):
        fi, ji = int(o[q][0]), int(o[q][1])
        if abs(fi - cut_frame) > window:
            continue
        trs = by_frame.get(fi, [])
        if ji >= len(trs):
            continue
        mb = trs[ji]['bbox']
        mcx, mcy = 0.5 * (mb[0] + mb[2]), 0.5 * (mb[1] + mb[3])
        mh = max(1.0, mb[3] - mb[1])
        marea = max(1.0, (mb[2] - mb[0]) * (mb[3] - mb[1]))
        for k, other in enumerate(trs):
            if k == ji or other.get('track_id') == tid:
                continue
            ob = other['bbox']
            ocx, ocy = 0.5 * (ob[0] + ob[2]), 0.5 * (ob[1] + ob[3])
            if float(np.hypot(mcx - ocx, mcy - ocy)) <= max_dist_h * mh:
                return True
            ix1, iy1 = max(mb[0], ob[0]), max(mb[1], ob[1])
            ix2, iy2 = min(mb[2], ob[2]), min(mb[3], ob[3])
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                oarea = max(1.0, (ob[2] - ob[0]) * (ob[3] - ob[1]))
                if inter / max(marea + oarea - inter, 1e-6) >= min_iou:
                    return True
    return False


def is_edge_sliver(bboxes, frame_w, edge_px=4.0, min_edge_share=0.90, max_wh=0.25):
    """True if a track/segment is a thin sliver clipped at the left or right frame edge.

    Such slivers show only part of a person, so their kit colour is unreliable and they must not
    be labelled REF/GK. Requires edge clipping (x1 <= edge_px or x2 >= frame_w - edge_px) in at
    least min_edge_share of the boxes and a median width/height ratio <= max_wh."""
    if not bboxes or not frame_w:
        return False
    clipped = sum(1 for b in bboxes if b[0] <= edge_px or b[2] >= frame_w - edge_px)
    ratios = [(b[2] - b[0]) / (b[3] - b[1]) for b in bboxes if b[3] > b[1]]
    if not ratios:
        return False
    return clipped >= min_edge_share * len(bboxes) and float(np.median(ratios)) <= max_wh


def main():

    ap = argparse.ArgumentParser()
    ap.add_argument('--tracks', required=True); ap.add_argument('--video', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--out_tracks', default=None); ap.add_argument('--out_teams_split', default=None)
    ap.add_argument('--homography', default=None, help='optional pitch_H.npz for near-goal GK vs midfield umpire role gating')
    ap.add_argument('--goal_margin_yd', type=float, default=18.0, help='max distance from either goal line (yd) to classify a non-team track as gk')
    ap.add_argument('--min_len', type=int, default=10)
    ap.add_argument('--smooth_win', type=int, default=9)
    ap.add_argument('--other_d', type=float, default=0.6)
    ap.add_argument('--other_min_len', type=int, default=8, help='minimum observations for a track to be labelled REF/GK')
    ap.add_argument('--yellow_db', type=float, default=12.0, help='Lab b* margin above max outfield team centroid for yellow officials')
    ap.add_argument('--pink_da', type=float, default=15.0, help='Lab a* margin above max outfield team centroid for pink/red officials')
    ap.add_argument('--official_sat', type=float, default=45.0, help='minimum median HSV saturation for yellow/pink officials')
    ap.add_argument('--gk_s', type=float, default=60.0)
    ap.add_argument('--gk_hue_lo', type=float, default=86.0)
    ap.add_argument('--gk_hue_hi', type=float, default=105.0)
    ap.add_argument('--gk_a', type=float, default=-1.5)
    ap.add_argument('--gk_min_len', type=int, default=10)
    ap.add_argument('--dark_gk_d', type=float, default=0.58)
    ap.add_argument('--dark_team_min_chroma', type=float, default=10.0)
    ap.add_argument('--dark_gk_dl', type=float, default=40.0)
    ap.add_argument('--dark_gk_max_chroma', type=float, default=12.0)
    ap.add_argument('--dark_gk_max_sat', type=float, default=30.0)
    ap.add_argument('--dark_gk_dark_l', type=float, default=78.0, help='upper-torso Lab L at or below which a low-chroma dark goalkeeper smock is accepted regardless of saturation')
    ap.add_argument('--lower_weight', type=float, default=1.0, help='multiplier on adaptive mid-band (shorts/skirt) weight')
    ap.add_argument('--sock_weight', type=float, default=1.0, help='multiplier on adaptive sock-band weight')
    ap.add_argument('--white_jersey_min_frac', type=float, default=0.15, help='min bright neutral-white pixel share in upper torso to rescue white jerseys with dark numbers/shadows')
    ap.add_argument('--olive_gk_max_l', type=float, default=125.0, help='max unmasked upper-torso Lab L for an olive/green goalkeeper smock')
    ap.add_argument('--olive_gk_max_a', type=float, default=1.5, help='max unmasked upper-torso Lab a* for an olive/green goalkeeper smock')
    ap.add_argument('--olive_gk_min_b', type=float, default=-12.0, help='min unmasked upper-torso Lab b* for an olive/green goalkeeper smock')
    ap.add_argument('--olive_gk_max_b', type=float, default=1.5, help='max unmasked upper-torso Lab b* for an olive/green goalkeeper smock')
    ap.add_argument('--olive_gk_min_len', type=int, default=6, help='minimum observations for an olive/green near-goal goalkeeper track or segment')
    ap.add_argument('--other_split_run', type=int, default=20, help='min smoothed run length to split REF/GK <-> team')
    ap.add_argument('--other_sandwich_min_run', type=int, default=50, help='min run length to keep an A->other->A or other->A->other sandwich')
    ap.add_argument('--team_split_run', type=int, default=25, help='min smoothed run length to split Team A <-> Team B')
    ap.add_argument('--team_split_margin', type=float, default=0.40, help='min 3-band score margin (0..1.5) to confirm an A <-> B split')
    safe_output.add_cli_args(ap)
    a = ap.parse_args()
    safe_output.configure_cli(a, [getattr(a, 'out', None), getattr(a, 'out_tracks', None), getattr(a, 'out_teams_split', None)])

    T = json.load(open(a.tracks))
    by = {f['win_frame']: f['tracks'] for f in T['frames']}
    H_yd = None
    if a.homography:
        npz = np.load(a.homography)
        if 'H_img_to_pitch_yd' in npz:
            H_yd = npz['H_img_to_pitch_yd']

    t0 = time.perf_counter()
    cap = cv2.VideoCapture(a.video); feats = {}; ufeats = {}; i = 0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    obs = collections.defaultdict(list)  # tid -> list of (frame, j, conf, height)
    heights = []
    while True:
        ok_r, fr = cap.read()
        if not ok_r: break
        if i in by:
            for j, tr in enumerate(by[i]):
                feats[(i, j)], ufeats[(i, j)] = extract_box_3band_features(fr, tr['bbox'], return_unmasked=True)
                h = tr['bbox'][3] - tr['bbox'][1]
                obs[tr['track_id']].append((i, j, tr.get('conf', 1.0), h))
                heights.append(h)
        i += 1
    cap.release()

    # ---- 3. track-level median features & unsupervised 2-team KMeans on upper-shirt Lab
    tids = sorted(obs)
    X_full, meta = [], []
    for tid in tids:
        o = obs[tid]
        sel = [x for x in o if x[2] >= 0.30] or o
        F = np.array([feats[(x[0], x[1])] for x in sel], float)
        with np.errstate(all='ignore'):
            v = np.nanmedian(F, axis=0)
        X_full.append(v); meta.append(dict(tid=tid, n=len(o), h=float(np.median([x[3] for x in o]))))
    X_full = np.array(X_full, float)
    HS = X_full[:, 9:11].copy()
    for c in range(2):
        col = HS[:, c]; med = np.nanmedian(col); col[np.isnan(col)] = med
    meta_n = np.array([m['n'] for m in meta])
    S = X_full[:, 0:3].copy()
    M_raw = X_full[:, 3:6].copy()
    K_raw = X_full[:, 6:9].copy()
    for c in range(3):
        col = S[:, c]; med = np.nanmedian(col); col[np.isnan(col)] = med
    med_h = float(np.median(heights)) if heights else 100.0
    fit = np.array([m['n'] >= a.min_len and 0.6 * med_h <= m['h'] <= 1.6 * med_h for m in meta])
    if fit.sum() < 4: fit = np.ones(len(meta), bool)

    # Upper-shirt standardized space for primary 2-team clustering & REF/GK outlier detection
    mu, sd = S[fit].mean(0), S[fit].std(0); sd = np.where(sd > 1e-6, sd, 1.0)
    Z = (S - mu) / sd
    km = KMeans(n_clusters=2, n_init=20, random_state=0).fit(Z[fit])
    lab = km.predict(Z)
    shirtL = [np.median([S[k, 0] for k in range(len(S)) if lab[k] == c]) for c in (0, 1)]
    dark = int(np.argmin(shirtL))
    team_name = {dark: 'A', 1 - dark: 'B'}
    v1_team = {meta[k]['tid']: team_name[lab[k]] for k in range(len(meta))}

    # ---- 4. robust upper-shirt centroids + REF/GK outlier detection (upper torso only, never socks)
    def wmean(P, w):
        return (P * w[:, None]).sum(0) / max(w.sum(), 1e-9)
    W = np.array([m['n'] for m in meta], float)
    cent = {}
    inlier_masks = {}
    for c in (0, 1):
        m = (lab == c) & fit
        cc = wmean(S[m], W[m])
        d = np.linalg.norm((S[m] - cc) / sd, axis=1)
        md = np.median(d); mad = np.median(np.abs(d - md)) * 1.4826
        idx = np.where(m)[0][d <= md + 3 * max(mad, 1e-6)]
        if len(idx) == 0: idx = np.where(m)[0]
        cent[c] = wmean(S[idx], W[idx])
        im = np.zeros(len(meta), bool)
        im[idx] = True
        inlier_masks[c] = im

    Cs = {c: (cent[c] - mu) / sd for c in (0, 1)}
    A_c, B_c = Cs[dark], Cs[1 - dark]
    sep = float(np.linalg.norm(A_c - B_c))

    d0 = np.linalg.norm(Z - Cs[0], axis=1); d1 = np.linalg.norm(Z - Cs[1], axis=1)
    dmin = np.minimum(d0, d1)
    a_max = max(cent[0][1], cent[1][1]); b_max = max(cent[0][2], cent[1][2])

    far = dmin > a.other_d * sep
    yellow = (S[:, 2] > b_max + a.yellow_db) & (HS[:, 1] >= a.official_sat) & (meta_n >= a.other_min_len)
    pink = (S[:, 1] > a_max + a.pink_da) & (HS[:, 1] >= a.official_sat) & (meta_n >= a.other_min_len)
    gk = (HS[:, 1] >= a.gk_s) & (HS[:, 0] >= a.gk_hue_lo) & (HS[:, 0] <= a.gk_hue_hi) & (S[:, 1] <= a.gk_a) & (meta_n >= a.gk_min_len)
    cent_dark, cent_light = cent[dark], cent[1 - dark]
    dark_gk = np.array([
        (meta_n[k] >= a.gk_min_len) and is_dark_gk_color(
            S[k], HS[k, 1], cent_dark, cent_light, bool(dmin[k] > a.dark_gk_d * sep),
            dark_team_min_chroma=a.dark_team_min_chroma, dark_gk_dl=a.dark_gk_dl,
            dark_gk_max_chroma=a.dark_gk_max_chroma, dark_gk_max_sat=a.dark_gk_max_sat,
            dark_gk_dark_l=a.dark_gk_dark_l,
        ) for k in range(len(meta))
    ], bool)

    # Unmasked upper-torso medians (olive/green smocks are partly removed by the turf mask)
    U = []
    for tid in tids:
        o = obs[tid]
        sel = [x for x in o if x[2] >= 0.30] or o
        FU = np.array([ufeats[(x[0], x[1])] for x in sel], float)
        with np.errstate(all='ignore'):
            U.append(np.nanmedian(FU, axis=0))
    U = np.array(U, float)
    olive_color = np.array([
        (meta_n[k] >= a.olive_gk_min_len) and is_olive_gk_color(
            U[k], cent_dark, olive_max_l=a.olive_gk_max_l, olive_max_a=a.olive_gk_max_a,
            olive_min_b=a.olive_gk_min_b, olive_max_b=a.olive_gk_max_b,
            dark_team_min_chroma=a.dark_team_min_chroma,
        ) for k in range(len(meta))
    ], bool)
    # Olive smocks are only goalkeepers when homography confirms the track stays near a goal.
    olive_gk = np.zeros(len(meta), bool)
    if H_yd is not None:
        for k in np.where(olive_color)[0]:
            pxy = project_footpoints(sorted(obs[meta[k]['tid']], key=lambda x: x[0]), T['frames'], H_yd)
            olive_gk[k] = near_goal_status(pxy, goal_margin_yd=a.goal_margin_yd) is True

    # Keep the 3-band team model fitted on the same inliers as before; olive keepers only change role labels.
    is_other = (far & (yellow | pink)) | (far & gk) | dark_gk
    is_other_role = is_other | olive_gk
    other_kind = {}
    for k in range(len(meta)):
        if not is_other_role[k]: continue
        tid = meta[k]['tid']
        if gk[k] or dark_gk[k] or olive_gk[k]: other_kind[tid] = 'goalkeeper'
        elif pink[k]: other_kind[tid] = 'pink'
        else: other_kind[tid] = 'yellow'

    # ---- 4b. Collect frame-level observations for clean outfield inliers & fit adaptive 3-band model
    clean_inliers = {c: (inlier_masks[c] & (~is_other)) for c in (0, 1)}
    box_band_obs = {b: {'A': [], 'B': []} for b in BAND_NAMES}
    band_slices = {'up': slice(0, 3), 'mid': slice(3, 6), 'sock': slice(6, 9)}
    for c in (0, 1):
        tname = team_name[c]
        for k in np.where(clean_inliers[c])[0]:
            tid = meta[k]['tid']
            for x in obs[tid]:
                fv = feats[(x[0], x[1])]
                for b, sl in band_slices.items():
                    v = fv[sl]
                    if not np.isnan(v).any():
                        box_band_obs[b][tname].append(v)

    kit_model = fit_3band_kit_model(
        band_feats=dict(up=S, mid=M_raw, sock=K_raw),
        cluster_labels=lab,
        inlier_masks=clean_inliers,
        track_weights=W,
        dark_cluster=dark,
        box_band_obs=box_band_obs,
        lower_weight_scale=a.lower_weight,
        sock_weight_scale=a.sock_weight,
    )

    # ---- 5. per-box 3-class labels + general mid-track team-flip & REF/GK-flip splitting
    idx_of = {meta[k]['tid']: k for k in range(len(meta))}
    h = a.smooth_win // 2
    seg_of_box = {}
    seg_label = {}
    next_id = max(tids) + 1 if tids else 1
    splits = []

    def classify_ab(up3, mid3, sock3, sat, wf):
        score, margin, up_score, sock_score = score_3band_team(up3, mid3, sock3, kit_model)
        # Rescue white jerseys with dark numbers/overlays or shadowed lower legs:
        # if upper torso already votes B (up_score > 0), shadowed socks never override a bright white top;
        # if upper torso is shadowed (up_score <= 0), allow rescue unless socks strongly vote A.
        if ((up_score >= 0.30 or sock_score > -0.25) and is_white_jersey_with_dark_overlay(
            wf, sat, cent_dark, cent_light, min_white_frac=a.white_jersey_min_frac
        )):
            return 'B', max(margin, 0.5)
        return ('A' if score < 0.0 else 'B'), margin

    def box_class_seq(o):
        """Per observation: 0='A', 1='B', 2=non-team, -1=unknown."""
        out = []
        for x in o:
            fv = feats[(x[0], x[1])]
            up3 = np.array(fv[0:3], float)
            mid3 = np.array(fv[3:6], float)
            sock3 = np.array(fv[6:9], float)
            hue, sat, wf = fv[9], fv[10], fv[11]
            if np.isnan(up3).any() and np.isnan(mid3).any() and np.isnan(sock3).any():
                out.append(-1); continue
            if not np.isnan(up3).any():
                zu = (up3 - mu) / sd
                dm = min(float(np.linalg.norm(zu - A_c)), float(np.linalg.norm(zu - B_c)))
                is_far = dm > a.other_d * sep
                sat_ok = (not np.isnan(sat)) and sat >= a.official_sat
                yel = is_far and sat_ok and (up3[2] > b_max + a.yellow_db)
                pnk = is_far and sat_ok and (up3[1] > a_max + a.pink_da)
                gkk = is_far and (not np.isnan(hue)) and (not np.isnan(sat)) and sat >= a.gk_s and a.gk_hue_lo <= hue <= a.gk_hue_hi and up3[1] <= a.gk_a
                dgk = is_dark_gk_color(
                    up3, sat, cent_dark, cent_light, bool(dm > a.dark_gk_d * sep),
                    dark_team_min_chroma=a.dark_team_min_chroma, dark_gk_dl=a.dark_gk_dl,
                    dark_gk_max_chroma=a.dark_gk_max_chroma, dark_gk_max_sat=a.dark_gk_max_sat,
                    dark_gk_dark_l=a.dark_gk_dark_l,
                )
                if yel or pnk or gkk or dgk:
                    out.append(2)
                    continue
            ab, _ = classify_ab(up3, mid3, sock3, sat, wf)
            out.append(0 if ab == 'A' else 1)
        return np.array(out, int)

    def seg_summary_label(o_seg, fallback):
        """Classify a segment using its median 3-band kit features and REF/GK role rules."""
        F = np.array([feats[(x[0], x[1])] for x in o_seg], float)
        with np.errstate(all='ignore'):
            med = np.nanmedian(F, axis=0)
        up3, mid3, sock3 = med[0:3], med[3:6], med[6:9]
        hue, sat, wf = med[9], med[10], med[11]
        if np.isnan(up3).any() and np.isnan(mid3).any() and np.isnan(sock3).any():
            return fallback, 0.0
        if not np.isnan(up3).any():
            zu = (up3 - mu) / sd
            dAu = float(np.linalg.norm(zu - A_c)); dBu = float(np.linalg.norm(zu - B_c))
            dm = min(dAu, dBu)
            is_far = dm > a.other_d * sep
            sat_ok = (not np.isnan(sat)) and sat >= a.official_sat
            yel = is_far and sat_ok and (up3[2] > b_max + a.yellow_db) and len(o_seg) >= a.other_min_len
            pnk = is_far and sat_ok and (up3[1] > a_max + a.pink_da) and len(o_seg) >= a.other_min_len
            gkk = is_far and (not np.isnan(hue)) and (not np.isnan(sat)) and sat >= a.gk_s and a.gk_hue_lo <= hue <= a.gk_hue_hi and up3[1] <= a.gk_a and len(o_seg) >= a.gk_min_len
            dgk = (len(o_seg) >= a.gk_min_len) and is_dark_gk_color(
                up3, sat, cent_dark, cent_light, bool(dm > a.dark_gk_d * sep),
                dark_team_min_chroma=a.dark_team_min_chroma, dark_gk_dl=a.dark_gk_dl,
                dark_gk_max_chroma=a.dark_gk_max_chroma, dark_gk_max_sat=a.dark_gk_max_sat,
                dark_gk_dark_l=a.dark_gk_dark_l,
            )
            ogk = False
            if not (yel or pnk or gkk or dgk) and H_yd is not None and len(o_seg) >= a.olive_gk_min_len:
                with np.errstate(all='ignore'):
                    umed = np.nanmedian(np.array([ufeats[(x[0], x[1])] for x in o_seg], float), axis=0)
                if is_olive_gk_color(umed, cent_dark, olive_max_l=a.olive_gk_max_l, olive_max_a=a.olive_gk_max_a,
                                     olive_min_b=a.olive_gk_min_b, olive_max_b=a.olive_gk_max_b,
                                     dark_team_min_chroma=a.dark_team_min_chroma):
                    ogk = near_goal_status(project_footpoints(o_seg, T['frames'], H_yd), goal_margin_yd=a.goal_margin_yd) is True
            if yel or pnk or gkk or dgk or ogk:
                if gkk or dgk or ogk:
                    kind = 'goalkeeper'
                elif pnk:
                    kind = 'pink'
                else:
                    kind = 'yellow'
                pxy = project_footpoints(o_seg, T['frames'], H_yd)
                role = classify_non_team_role(kind, pitch_xy=pxy, goal_margin_yd=a.goal_margin_yd)
                return role, dm / max(sep, 1e-6)
        return classify_ab(up3, mid3, sock3, sat, wf)

    def boxes_of(o_seg):
        return [T['frames'][x[0]]['tracks'][x[1]]['bbox'] for x in o_seg]

    def base_team_label(o_seg, fallback):
        """Nearest outfield team (A/B) from the segment median 3-band kit features, ignoring REF/GK rules."""
        F = np.array([feats[(x[0], x[1])] for x in o_seg], float)
        with np.errstate(all='ignore'):
            med = np.nanmedian(F, axis=0)
        if np.isnan(med[0:3]).any() and np.isnan(med[3:6]).any() and np.isnan(med[6:9]).any():
            return fallback if fallback in ('A', 'B') else 'A'
        ab, _ = classify_ab(med[0:3], med[3:6], med[6:9], med[10], med[11])
        return ab

    def guard_edge_sliver(label, o_seg, fallback):
        if label in NON_TEAM_LABELS and is_edge_sliver(boxes_of(o_seg), frame_w):
            return base_team_label(o_seg, fallback)
        return label

    for tid in tids:
        o = sorted(obs[tid], key=lambda x: x[0])
        k0 = idx_of[tid]
        raw = box_class_seq(o)
        valid = raw >= 0
        if valid.any() and not valid.all():
            vk = np.where(valid)[0]
            for q in np.where(~valid)[0]:
                raw[q] = raw[vk[np.argmin(np.abs(vk - q))]]
        elif not valid.any():
            raw[:] = 0 if v1_team[tid] == 'A' else 1

        # Smooth 3-class sequence by majority vote over +-h
        sm = np.empty_like(raw)
        for q in range(len(o)):
            w = raw[max(0, q - h):q + h + 1]
            vals, cnts = np.unique(w, return_counts=True)
            sm[q] = vals[int(np.argmax(cnts))]

        # Collect contiguous runs
        runs = []
        for q, v in enumerate(sm):
            if runs and runs[-1][0] == v: runs[-1][2] = q
            else: runs.append([int(v), q, q])

        # Keep runs long enough to represent a real identity switch
        long_runs = []
        for r in runs:
            rlen = r[2] - r[1] + 1
            req = a.other_split_run if r[0] == 2 else a.team_split_run
            if rlen >= req:
                if long_runs and long_runs[-1][0] == r[0]:
                    long_runs[-1][2] = r[2]
                else:
                    long_runs.append(list(r))

        long_runs = suppress_other_sandwiches(long_runs, sandwich_min_run=a.other_sandwich_min_run)
        # Candidate cuts between adjacent long runs of different classes
        cand_cuts = [r1[1] for r0, r1 in zip(long_runs, long_runs[1:]) if r0[0] != r1[0]]
        # Validate cuts by checking each resulting segment's median colour
        valid_cuts = []
        if cand_cuts:
            pts = [0] + cand_cuts + [len(o)]
            cur_start = 0
            for idx_c in range(len(cand_cuts)):
                c_pos = cand_cuts[idx_c]
                next_end = pts[idx_c + 2]
                lab_l, mar_l = seg_summary_label(o[cur_start:c_pos], v1_team[tid])
                lab_r, mar_r = seg_summary_label(o[c_pos:next_end], v1_team[tid])
                if lab_l != lab_r:
                    is_non_team_cut = (lab_l in NON_TEAM_LABELS or lab_r in NON_TEAM_LABELS)
                    if is_non_team_cut or (
                        mar_l >= a.team_split_margin and mar_r >= a.team_split_margin
                        and has_crossing_or_jump(o, c_pos, by, tid)
                    ):
                        valid_cuts.append(c_pos)
                        cur_start = c_pos

        if not valid_cuts:
            sid = tid
            if is_other_role[k0]:
                pxy = project_footpoints(o, T['frames'], H_yd)
                role = classify_non_team_role(other_kind.get(tid), pitch_xy=pxy, goal_margin_yd=a.goal_margin_yd)
                seg_label[sid] = guard_edge_sliver(role, o, v1_team[tid])
            else:
                sl, _ = seg_summary_label(o, v1_team[tid])
                seg_label[sid] = sl if sl in ('A', 'B') else v1_team[tid]
                seg_label[sid] = guard_edge_sliver(seg_label[sid], o, v1_team[tid])
            for x in o: seg_of_box[(x[0], x[1])] = sid
            continue

        bounds = [0] + valid_cuts + [len(o)]
        new_ids = []
        for s_i, (s0, e0) in enumerate(zip(bounds, bounds[1:])):
            sid = tid if s_i == 0 else next_id
            if s_i > 0: next_id += 1; new_ids.append(sid)
            sl, _ = seg_summary_label(o[s0:e0], v1_team[tid])
            seg_label[sid] = guard_edge_sliver(sl, o[s0:e0], v1_team[tid])
            for x in o[s0:e0]:
                seg_of_box[(x[0], x[1])] = sid
        splits.append(dict(track=tid, cuts_at_frames=[int(o[c][0]) for c in valid_cuts], new_ids=new_ids))

    teams_in = [[seg_label[seg_of_box[(n, j)]] for j in range(len(fr['tracks']))] for n, fr in enumerate(T['frames'])]
    track_label = {}
    for tid in tids:
        o = obs[tid]
        c = collections.Counter(seg_label[seg_of_box[(x[0], x[1])]] for x in o)
        track_label[tid] = c.most_common(1)[0][0]
    el = time.perf_counter() - t0
    diag = {str(meta[k]['tid']): dict(
            n=meta[k]['n'],
            shirt=[round(float(v), 1) for v in S[k]],
            lower=[round(float(v), 1) if np.isfinite(v) else None for v in M_raw[k]],
            socks=[round(float(v), 1) if np.isfinite(v) else None for v in K_raw[k]],
            sat=round(float(HS[k, 1]), 1),
            d_min=round(float(dmin[k]), 2), far=bool(far[k]), yellow=bool(yellow[k]), pink=bool(pink[k]),
            gk=bool(gk[k] or dark_gk[k] or olive_gk[k]), dark_gk=bool(dark_gk[k]), olive_gk=bool(olive_gk[k]),
            unmasked_upper=[round(float(v), 1) if np.isfinite(v) else None for v in U[k]], v1=v1_team[meta[k]['tid']], v2=track_label[meta[k]['tid']])
            for k in range(len(meta))}
    json.dump(dict(teams=teams_in, track_team={str(k): v for k, v in track_label.items()}, track_team_v1={str(k): v for k, v in v1_team.items()},
                   other_tracks=sorted(int(meta[k]['tid']) for k in range(len(meta)) if is_other_role[k]), other_kind={str(k): v for k, v in other_kind.items()},
                   splits=splits,
                   centroids_lab={t: [round(float(v), 1) for v in kit_model['cent']['up'][t]] for t in ('A', 'B')},
                   centroids_lower_lab={t: [round(float(v), 1) for v in kit_model['cent']['mid'][t]] for t in ('A', 'B')},
                   centroids_sock_lab={t: [round(float(v), 1) for v in kit_model['cent']['sock'][t]] for t in ('A', 'B')},
                   band_separation={b: round(float(kit_model['sep'][b]), 3) for b in BAND_NAMES},
                   band_weights={b: round(float(kit_model['weights'][b]), 3) for b in BAND_NAMES},
                   separation_std=round(sep, 3),
                   params=dict(other_d=a.other_d, other_min_len=a.other_min_len, yellow_db=a.yellow_db, pink_da=a.pink_da,
                               official_sat=a.official_sat, gk_s=a.gk_s, gk_hue=[a.gk_hue_lo, a.gk_hue_hi], gk_a=a.gk_a,
                               dark_gk_max_sat=a.dark_gk_max_sat, white_jersey_min_frac=a.white_jersey_min_frac,
                               goal_margin_yd=a.goal_margin_yd,
                               lower_weight=a.lower_weight, sock_weight=a.sock_weight,
                               team_split_run=a.team_split_run, team_split_margin=a.team_split_margin,
                               other_split_run=a.other_split_run),
                   diag=diag, runtime_s=round(el, 2)), safe_output.cli_open(a.out, 'w'))
    if a.out_tracks:
        T2 = dict(T); T2['name'] = str(T.get('name', '')) + '_v3split'
        T2['frames'] = [dict(f, tracks=[dict(t, track_id=int(seg_of_box[(n, j)])) for j, t in enumerate(f['tracks'])]) for n, f in enumerate(T['frames'])]
        json.dump(T2, safe_output.cli_open(a.out_tracks, 'w'))
        if a.out_teams_split:
            ts = [[seg_label[t['track_id']] for t in f['tracks']] for f in T2['frames']]
            json.dump(dict(teams=ts), safe_output.cli_open(a.out_teams_split, 'w'))
    cnt = collections.Counter(track_label.values())
    bw = {b: round(kit_model['weights'][b], 2) for b in BAND_NAMES}
    bs = {b: round(kit_model['sep'][b], 2) for b in BAND_NAMES}
    print(f"{a.out}: {len(tids)} tracks, labels {dict(cnt)}, band_sep={bs}, band_w={bw}, other {other_kind}, splits {[(s['track'], s['cuts_at_frames']) for s in splits]}, {el:.2f}s")

if __name__ == '__main__':
    main()
