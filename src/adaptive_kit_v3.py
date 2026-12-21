#!/usr/bin/env python3
"""Adaptive per-game kit classifier v3.2: upper+lower kit clustering, explicit umpire/gk roles
(neon yellow / neon pink-red officials and teal-cyan / dark-smock goalkeepers, strictly far from both
outfield team centroids, with optional pitch-homography near-goal gating), and general mid-track
team-flip + non-team-flip splitting.

Input should be the on-field tracks from pitch_mask.py, so off-field objects do not take part in the clustering.

python adaptive_kit_v3.py --tracks tracks_onfield.json --video clip.mp4 --out teams_v3.json \
    --out_tracks tracks_v3split.json --out_teams_split teams_v3split.json [--homography pitch_H.npz]
"""
import argparse, json, time, collections
import cv2, numpy as np
from sklearn.cluster import KMeans

NON_TEAM_LABELS = ('other', 'umpire', 'gk')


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
    ap.add_argument('--lower_weight', type=float, default=0.45, help='weight of lower-kit (skirt/shorts) Lab features in A/B team voting')
    ap.add_argument('--white_jersey_min_frac', type=float, default=0.15, help='min bright neutral-white pixel share in upper torso to rescue white jerseys with dark numbers/shadows')
    ap.add_argument('--other_split_run', type=int, default=20, help='min smoothed run length to split REF/GK <-> team')
    ap.add_argument('--other_sandwich_min_run', type=int, default=50, help='min run length to keep an A->other->A or other->A->other sandwich')
    ap.add_argument('--team_split_run', type=int, default=25, help='min smoothed run length to split Team A <-> Team B')
    ap.add_argument('--team_split_margin', type=float, default=0.35, help='min centroid distance margin (in sep units) to confirm an A <-> B split')
    a = ap.parse_args()

    T = json.load(open(a.tracks))
    by = {f['win_frame']: f['tracks'] for f in T['frames']}
    H_yd = None
    if a.homography:
        npz = np.load(a.homography)
        if 'H_img_to_pitch_yd' in npz:
            H_yd = npz['H_img_to_pitch_yd']

    def region_feat(img, mask_ok, y0, y1, x0, x1):
        c = img[y0:y1, x0:x1]; m = mask_ok[y0:y1, x0:x1]
        if c.size == 0 or m.sum() < 0.15 * m.size:
            return [np.nan, np.nan, np.nan], None
        px = c[m].astype(float)
        return [float(np.median(px[:, 0])), float(np.median(px[:, 1])) - 128, float(np.median(px[:, 2])) - 128], px

    def box_feat(f, b):
        x1, y1, x2, y2 = [int(round(z)) for z in b]
        x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(f.shape[1], x2), min(f.shape[0], y2)
        c = f[y1:y2, x1:x2]
        if c.size == 0 or c.shape[0] < 6 or c.shape[1] < 4:
            return [np.nan] * 9
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (30, 40, 30), (95, 255, 255))
        green = cv2.dilate(green, np.ones((3, 3), np.uint8))
        ok = green == 0
        lab = cv2.cvtColor(c, cv2.COLOR_BGR2Lab)
        h, w = c.shape[:2]
        y_u0, y_u1 = int(.15 * h), max(int(.15 * h) + 1, int(.45 * h))
        y_l0, y_l1 = int(.50 * h), max(int(.50 * h) + 1, int(.72 * h))
        x_0, x_1 = int(.25 * w), max(int(.25 * w) + 1, int(.75 * w))
        up, up_px = region_feat(lab, ok, y_u0, y_u1, x_0, x_1)
        lo, _ = region_feat(lab, ok, y_l0, y_l1, x_0, x_1)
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
        return up + lo + hue_sat + [white_frac]

    t0 = time.perf_counter()
    cap = cv2.VideoCapture(a.video); feats = {}; i = 0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    obs = collections.defaultdict(list)  # tid -> list of (frame, j, conf, height)
    heights = []
    while True:
        ok, f = cap.read()
        if not ok: break
        for j, t in enumerate(by.get(i, [])):
            feats[(i, j)] = box_feat(f, t['bbox'])
            obs[t['track_id']].append((i, j, t.get('conf', 1.0), t['bbox'][3] - t['bbox'][1]))
            heights.append(t['bbox'][3] - t['bbox'][1])
        i += 1
    cap.release()

    tids = sorted(obs)
    X = []; meta = []
    for tid in tids:
        o = obs[tid]
        sel = [x for x in o if x[2] >= 0.30] or o
        F = np.array([feats[(x[0], x[1])] for x in sel], float)
        with np.errstate(all='ignore'):
            v = np.nanmedian(F, axis=0)
        X.append(v); meta.append(dict(tid=tid, n=len(o), h=float(np.median([x[3] for x in o]))))
    X = np.array(X)
    HS = X[:, 6:8].copy()
    for c in range(2):
        col = HS[:, c]; med = np.nanmedian(col); col[np.isnan(col)] = med
    meta_n = np.array([m['n'] for m in meta])
    X = X[:, :6]
    for c in range(X.shape[1]):
        col = X[:, c]; med = np.nanmedian(col); col[np.isnan(col)] = med
    med_h = float(np.median(heights)) if heights else 100.0
    fit = np.array([m['n'] >= a.min_len and 0.6 * med_h <= m['h'] <= 1.6 * med_h for m in meta])
    if fit.sum() < 4: fit = np.ones(len(meta), bool)

    # Upper-shirt standardized space for primary 2-team clustering & REF/GK outlier detection
    S = X[:, :3]
    mu, sd = S[fit].mean(0), S[fit].std(0); sd = np.where(sd > 1e-6, sd, 1.0)
    Z = (S - mu) / sd
    km = KMeans(n_clusters=2, n_init=20, random_state=0).fit(Z[fit])
    lab = km.predict(Z)
    shirtL = [np.median([X[k, 0] for k in range(len(X)) if lab[k] == c]) for c in (0, 1)]
    dark = int(np.argmin(shirtL))
    team_name = {dark: 'A', 1 - dark: 'B'}
    v1_team = {meta[k]['tid']: team_name[lab[k]] for k in range(len(meta))}

    # ---- 4. robust team centroids (upper shirt AND lower kit) + REF/GK bucket
    def wmean(P, w):
        return (P * w[:, None]).sum(0) / max(w.sum(), 1e-9)
    W = np.array([m['n'] for m in meta], float)
    cent = {}
    cent_lo = {}
    L_all = X[:, 3:6]
    mu_lo, sd_lo = L_all[fit].mean(0), L_all[fit].std(0); sd_lo = np.where(sd_lo > 1e-6, sd_lo, 1.0)
    for c in (0, 1):
        m = (lab == c) & fit
        cc = wmean(S[m], W[m])
        d = np.linalg.norm((S[m] - cc) / sd, axis=1)
        md = np.median(d); mad = np.median(np.abs(d - md)) * 1.4826
        idx = np.where(m)[0][d <= md + 3 * max(mad, 1e-6)]
        if len(idx) == 0: idx = np.where(m)[0]
        cent[c] = wmean(S[idx], W[idx])
        cent_lo[c] = wmean(L_all[idx], W[idx])

    Cs = {c: (cent[c] - mu) / sd for c in (0, 1)}
    Cs_lo = {c: (cent_lo[c] - mu_lo) / sd_lo for c in (0, 1)}
    A_c, B_c = Cs[dark], Cs[1 - dark]
    A_lo, B_lo = Cs_lo[dark], Cs_lo[1 - dark]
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

    is_other = (far & (yellow | pink)) | (far & gk) | dark_gk
    other_kind = {}
    for k in range(len(meta)):
        if not is_other[k]: continue
        tid = meta[k]['tid']
        if gk[k] or dark_gk[k]: other_kind[tid] = 'goalkeeper'
        elif pink[k]: other_kind[tid] = 'pink'
        else: other_kind[tid] = 'yellow'

    # ---- 5. per-box 3-class labels + general mid-track team-flip & REF/GK-flip splitting
    idx_of = {meta[k]['tid']: k for k in range(len(meta))}
    h = a.smooth_win // 2
    seg_of_box = {}
    seg_label = {}
    next_id = max(tids) + 1 if tids else 1
    splits = []
    lw = a.lower_weight

    def team_dists(up3, lo3):
        zu = (up3 - mu) / sd
        dA = float(np.linalg.norm(zu - A_c))
        dB = float(np.linalg.norm(zu - B_c))
        if lw > 0 and not np.isnan(lo3).any():
            zl = (lo3 - mu_lo) / sd_lo
            dA = float(np.hypot(dA, lw * np.linalg.norm(zl - A_lo)))
            dB = float(np.hypot(dB, lw * np.linalg.norm(zl - B_lo)))
        return dA, dB

    def box_class_seq(o):
        """Per observation: 0='A', 1='B', 2=non-team, -1=unknown."""
        out = []
        for x in o:
            fv = feats[(x[0], x[1])]
            up3 = np.array(fv[:3], float)
            lo3 = np.array(fv[3:6], float)
            hue, sat, wf = fv[6], fv[7], fv[8]
            if np.isnan(up3).any():
                out.append(-1); continue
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
            elif is_white_jersey_with_dark_overlay(
                wf, sat, cent_dark, cent_light, min_white_frac=a.white_jersey_min_frac
            ):
                out.append(1)
            else:
                dA, dB = team_dists(up3, lo3)
                out.append(0 if dA < dB else 1)
        return np.array(out, int)

    def seg_summary_label(o_seg, fallback):
        """Classify a segment using its median upper+lower kit features and REF/GK role rules."""
        F = np.array([feats[(x[0], x[1])] for x in o_seg], float)
        with np.errstate(all='ignore'):
            med = np.nanmedian(F, axis=0)
        up3, lo3 = med[:3], med[3:6]
        hue, sat, wf = med[6], med[7], med[8]
        if np.isnan(up3).any():
            return fallback, 0.0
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
        if yel or pnk or gkk or dgk:
            if gkk or dgk:
                kind = 'goalkeeper'
            elif pnk:
                kind = 'pink'
            else:
                kind = 'yellow'
            pxy = project_footpoints(o_seg, T['frames'], H_yd)
            role = classify_non_team_role(kind, pitch_xy=pxy, goal_margin_yd=a.goal_margin_yd)
            return role, dm / max(sep, 1e-6)
        dA, dB = team_dists(up3, lo3)
        margin = abs(dA - dB) / max(sep, 1e-6)
        if is_white_jersey_with_dark_overlay(
            wf, sat, cent_dark, cent_light, min_white_frac=a.white_jersey_min_frac
        ):
            return 'B', max(margin, 0.5)
        return ('A' if dA < dB else 'B'), margin

    def boxes_of(o_seg):
        return [T['frames'][x[0]]['tracks'][x[1]]['bbox'] for x in o_seg]

    def base_team_label(o_seg, fallback):
        """Nearest outfield team (A/B) from the segment median kit features, ignoring REF/GK rules."""
        F = np.array([feats[(x[0], x[1])] for x in o_seg], float)
        with np.errstate(all='ignore'):
            med = np.nanmedian(F, axis=0)
        if np.isnan(med[:3]).any():
            return fallback if fallback in ('A', 'B') else 'A'
        if is_white_jersey_with_dark_overlay(
            med[8], med[7], cent_dark, cent_light, min_white_frac=a.white_jersey_min_frac
        ):
            return 'B'
        dA, dB = team_dists(med[:3], med[3:6])
        return 'A' if dA < dB else 'B'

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
            # Greedily keep cuts where left and right segments genuinely classify differently with margin
            pts = [0] + cand_cuts + [len(o)]
            cur_start = 0
            for idx_c in range(len(cand_cuts)):
                c_pos = cand_cuts[idx_c]
                next_end = pts[idx_c + 2]
                lab_l, mar_l = seg_summary_label(o[cur_start:c_pos], v1_team[tid])
                lab_r, mar_r = seg_summary_label(o[c_pos:next_end], v1_team[tid])
                if lab_l != lab_r:
                    # For A <-> B flips, require clear centroid margin on both sides so shadows/occlusions don't over-split
                    if (lab_l in NON_TEAM_LABELS or lab_r in NON_TEAM_LABELS) or (mar_l >= a.team_split_margin and mar_r >= a.team_split_margin):
                        valid_cuts.append(c_pos)
                        cur_start = c_pos

        if not valid_cuts:
            sid = tid
            if is_other[k0]:
                pxy = project_footpoints(o, T['frames'], H_yd)
                role = classify_non_team_role(other_kind.get(tid), pitch_xy=pxy, goal_margin_yd=a.goal_margin_yd)
                seg_label[sid] = guard_edge_sliver(role, o, v1_team[tid])
            else:
                # Use upper+lower kit summary for team assignment (helps dark-shirt players with bare arms)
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
    diag = {str(meta[k]['tid']): dict(n=meta[k]['n'], shirt=[round(float(v), 1) for v in S[k]],
            lower=[round(float(v), 1) for v in L_all[k]], sat=round(float(HS[k, 1]), 1),
            d_min=round(float(dmin[k]), 2), far=bool(far[k]), yellow=bool(yellow[k]), pink=bool(pink[k]),
            gk=bool(gk[k] or dark_gk[k]), dark_gk=bool(dark_gk[k]), v1=v1_team[meta[k]['tid']], v2=track_label[meta[k]['tid']]) for k in range(len(meta))}
    json.dump(dict(teams=teams_in, track_team={str(k): v for k, v in track_label.items()}, track_team_v1={str(k): v for k, v in v1_team.items()},
                   other_tracks=sorted(int(meta[k]['tid']) for k in range(len(meta)) if is_other[k]), other_kind={str(k): v for k, v in other_kind.items()},
                   splits=splits, centroids_lab={team_name[c]: [round(float(v), 1) for v in cent[c]] for c in (0, 1)},
                   centroids_lower_lab={team_name[c]: [round(float(v), 1) for v in cent_lo[c]] for c in (0, 1)},
                   separation_std=round(sep, 3),
                   params=dict(other_d=a.other_d, other_min_len=a.other_min_len, yellow_db=a.yellow_db, pink_da=a.pink_da,
                               official_sat=a.official_sat, gk_s=a.gk_s, gk_hue=[a.gk_hue_lo, a.gk_hue_hi], gk_a=a.gk_a,
                               dark_gk_max_sat=a.dark_gk_max_sat, white_jersey_min_frac=a.white_jersey_min_frac,
                               goal_margin_yd=a.goal_margin_yd,
                               lower_weight=a.lower_weight, team_split_run=a.team_split_run, other_split_run=a.other_split_run),
                   diag=diag, runtime_s=round(el, 2)), open(a.out, 'w'))
    if a.out_tracks:
        T2 = dict(T); T2['name'] = str(T.get('name', '')) + '_v3split'
        T2['frames'] = [dict(f, tracks=[dict(t, track_id=int(seg_of_box[(n, j)])) for j, t in enumerate(f['tracks'])]) for n, f in enumerate(T['frames'])]
        json.dump(T2, open(a.out_tracks, 'w'))
        if a.out_teams_split:
            ts = [[seg_label[t['track_id']] for t in f['tracks']] for f in T2['frames']]
            json.dump(dict(teams=ts), open(a.out_teams_split, 'w'))
    cnt = collections.Counter(track_label.values())
    print(f"{a.out}: {len(tids)} tracks, labels {dict(cnt)}, other {other_kind}, splits {[(s['track'], s['cuts_at_frames']) for s in splits]}, {el:.2f}s")

if __name__ == '__main__':
    main()
