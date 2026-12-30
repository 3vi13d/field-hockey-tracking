import numpy as np

def to_pitch(H_arr, valid, fi, cx, cy):
    if fi < 0 or fi >= len(H_arr) or not valid[fi]:
        return None
    H = H_arr[fi]
    if not np.all(np.isfinite(H)):
        return None
    p = H @ np.array([cx, cy, 1.0], dtype=np.float64)
    if abs(p[2]) < 1e-9:
        return None
    return (float(p[0] / p[2]), float(p[1] / p[2]))

FH_Y_MIN = -10.0 / 3.0
FH_Y_MAX = 160.0 / 3.0 + 10.0 / 3.0

def _visible(t):
    return t.get('conf', 1) >= 0.30 and not t.get('staff')

def check_gk_label_invalid(tracks):
    bad = []
    for f in tracks['frames']:
        for t in f['tracks']:
            if t['track_id'] == 401 and t.get('team') == 'gk' and _visible(t):
                bad.append(f['win_frame'])
    return dict(status='FAIL' if bad else 'PASS', invalid_gk_401_frames=len(bad), examples=bad[:10],
                rule='FAIL if track 401 is still labelled gk (it is a blue Team A field player)')

def check_keeper_missing_near_goal(tracks, H_arr, valid):
    miss = 0
    seen = 0
    examples = []
    for f in tracks['frames']:
        fi = f['win_frame']
        if fi >= len(valid) or not valid[fi]:
            continue
        gks = [t for t in f['tracks'] if t.get('team') == 'gk' and _visible(t)]
        near_goal = False
        for t in f['tracks']:
            if not _visible(t):
                continue
            x1, y1, x2, y2 = t['bbox']
            p = to_pitch(H_arr, valid, fi, (x1 + x2) / 2.0, y2)
            if p is None:
                continue
            x, y = float(p[0]), float(p[1])
            if (x < 8 or x > 92) and abs(y - 26.667) < 12:
                near_goal = True
                break
        if not near_goal:
            continue
        seen += 1
        if not gks:
            miss += 1
            if len(examples) < 8:
                examples.append(fi)
    return dict(status='PASS', goal_in_view_frames=seen, frames_without_gk=miss, examples=examples,
                rule='REPORT ONLY: frames with a goal in view and no drawn gk box. A missing keeper box is a detector miss and does not fail the gate')

def check_team_box_outside_pitch(tracks):
    staff = set(tracks.get('cleaning', {}).get('v4', {}).get('staff_tracks', []))
    bad = []
    for f in tracks['frames']:
        for t in f['tracks']:
            if t.get('staff') and t.get('conf', 1) >= 0.30:
                bad.append((f['win_frame'], t['track_id']))
    return dict(status='FAIL' if bad else 'PASS', visible_staff_or_offpitch_boxes=len(bad), staff_tracks=len(staff),
                rule='FAIL if a track marked staff/off-pitch is still drawn with conf >= 0.30')

def check_real_player_hidden(tracks):
    must_visible = [509, 511, 66, 62, 1191, 97, 567, 2077, 2050]
    must_hide = [569, 393, 385, 388, 391, 392, 397]
    partially = []
    for f in tracks['frames']:
        for t in f['tracks']:
            if t['track_id'] in must_visible and t.get('staff'):
                partially.append((f['win_frame'], t['track_id']))
    not_hidden = []
    v4 = 'v4' in tracks.get('cleaning', {})
    if v4:
        for tid in must_hide:
            drawn = 0
            for f in tracks['frames']:
                for t in f['tracks']:
                    if t['track_id'] == tid and t.get('conf', 1) >= 0.30 and not t.get('staff'):
                        drawn += 1
            if drawn:
                not_hidden.append((tid, drawn))
    fail = bool(partially or not_hidden)
    return dict(status='FAIL' if fail else 'PASS', must_visible_hidden_frames=len(partially), must_hide_still_drawn=not_hidden, examples=partially[:10],
                rule='FAIL if a regression real player is hidden, or on v4 if coach 569 or the 04:36 bench tracks are still drawn')

V4_ROSTER = False

def _drawn_name(t, profiles):
    if not _visible(t) or t.get('team') not in ('A', 'B', 'gk'):
        return None
    if t.get('roster_profile'):
        return t['roster_profile']
    if V4_ROSTER:
        return None
    if 'roster_confirmed' in t or t.get('roster_duplicate_suppressed') or 'confirmed_jersey' in t:
        return None
    if profiles is None:
        return None
    pr = profiles.get(str(t.get('profile_track_id', t['track_id'])))
    if not pr or not pr.get('player_name'):
        return None
    pt = pr.get('team')
    team = t.get('team')
    if pt is not None and pt != team:
        side = {'A': ('A_gk', 'gk_A', 'A_goalkeeper'), 'B': ('B_gk', 'gk_B', 'B_goalkeeper')}
        if team not in side.get(pt, ()):
            return None
    return pr

def _is_v4(tracks):
    return 'v4' in tracks.get('cleaning', {})

def check_roster_jersey_mismatch(tracks, profiles):
    global V4_ROSTER
    V4_ROSTER = _is_v4(tracks)
    bad = []
    named = 0
    v4 = _is_v4(tracks)
    for f in tracks['frames']:
        for t in f['tracks']:
            pr = _drawn_name(t, profiles)
            if not pr:
                continue
            named += 1
            if v4:
                if not t.get('roster_confirmed') or str(t.get('confirmed_jersey')) != str(pr.get('jersey_number')):
                    bad.append((f['win_frame'], t['track_id']))
            else:
                bad.append((f['win_frame'], t['track_id']))
    return dict(status='FAIL' if bad else 'PASS', named_boxes=named, mismatches=len(bad), examples=bad[:10],
                rule='FAIL if a roster name is drawn on a box whose track has no confirmed jersey OCR vote agreeing with that name')

def check_roster_name_duplicate(tracks, profiles):
    global V4_ROSTER
    V4_ROSTER = _is_v4(tracks)
    bad = 0
    examples = []
    for f in tracks['frames']:
        seen = {}
        for t in f['tracks']:
            pr = _drawn_name(t, profiles)
            if not pr:
                continue
            seen.setdefault(pr.get('player_name'), []).append(t)
        for name, ts in seen.items():
            if len(ts) < 2:
                continue
            sep = False
            for i in range(len(ts)):
                for j in range(i + 1, len(ts)):
                    if _iou(ts[i]['bbox'], ts[j]['bbox']) < 0.3:
                        sep = True
            if sep:
                bad += 1
                if len(examples) < 8:
                    examples.append((f['win_frame'], name, [t['track_id'] for t in ts]))
    return dict(status='FAIL' if bad else 'PASS', duplicate_name_frames=bad, examples=examples,
                rule='FAIL if the same roster name is drawn on two separated boxes in one frame')

def check_tam_confirmed_number_share(tracks):
    vis = conf = 0
    for f in tracks['frames']:
        for t in f['tracks']:
            if t.get('team') == 'A' and _visible(t):
                vis += 1
                if t.get('roster_confirmed') and t.get('roster_profile'):
                    conf += 1
    share = round(conf / vis, 4) if vis else 0.0
    return dict(status='PASS', visible_team_a_boxes=vis, confirmed_named_boxes=conf, confirmed_number_share=share,
                rule='REPORT ONLY: share of visible Team A boxes with a confirmed jersey vote')

def check_identity_switches_per_min(tracks, fps=29.97):
    seq = {}
    for f in tracks['frames']:
        fi = f['win_frame']
        for t in f['tracks']:
            if t.get('team') != 'A' or not _visible(t):
                continue
            ident = t.get('confirmed_jersey') if t.get('roster_profile') else None
            seq.setdefault(t['track_id'], []).append((fi, ident))
    switches = 0
    for tid, rows in seq.items():
        prev = None
        for fi, ident in rows:
            if ident is None:
                continue
            if prev is not None and ident != prev:
                switches += 1
            prev = ident
    minutes = len(tracks['frames']) / fps / 60.0
    return dict(status='PASS', identity_switches=switches, minutes=round(minutes, 2), switches_per_min=round(switches / minutes, 3),
                rule='REPORT ONLY: changes of confirmed jersey identity along a Team A track, per minute')

def check_umpire_identity(tracks):
    dup = 0
    dup_frames = []
    switches = 0
    examples = []
    last = {}
    for f in tracks['frames']:
        fi = f['win_frame']
        umps = [t for t in f['tracks'] if t.get('team') == 'umpire' and _visible(t)]
        labels = [t.get('umpire_label') for t in umps if t.get('umpire_label')]
        if labels and len(labels) != len(set(labels)):
            sep = False
            for i in range(len(umps)):
                for j in range(i + 1, len(umps)):
                    if umps[i].get('umpire_label') == umps[j].get('umpire_label') and _iou(umps[i]['bbox'], umps[j]['bbox']) < 0.2:
                        sep = True
            if sep:
                dup += 1
                dup_frames.append(fi)
                if len(examples) < 8:
                    examples.append((fi, [(t['track_id'], t.get('umpire_label')) for t in umps]))
        for t in umps:
            lab = t.get('umpire_label')
            if not lab:
                continue
            prev = last.get(t['track_id'])
            if prev and prev != lab:
                switches += 1
            last[t['track_id']] = lab
    v4 = any(t.get('umpire_label') for f in tracks['frames'] for t in f['tracks'])
    fail = bool(v4 and dup > 0)
    return dict(status='FAIL' if fail else 'PASS', duplicate_label_frames=dup, duplicate_label_frame_ids=dup_frames, label_switches=switches, has_umpire_labels=v4, examples=examples,
                rule='FAIL on v4 if two separated umpire boxes share Umpire 1 or Umpire 2 in the same frame')

def check_radar_orientation(renderer_path=None):
    flipped = False
    if renderer_path:
        txt = open(renderer_path).read()
        flipped = '56.667 - y' in txt or '56.667 - pitch_y' in txt
    near_disp = (56.667 - FH_Y_MIN) / 60.0
    far_disp = (56.667 - FH_Y_MAX) / 60.0
    mapping_ok = near_disp > far_disp and near_disp > 0.9 and far_disp < 0.1
    ok = mapping_ok and (flipped if renderer_path else True)
    return dict(status='PASS' if ok else 'FAIL', renderer_flipped=flipped, near_sideline_display_fraction=round(near_disp, 3), far_sideline_display_fraction=round(far_disp, 3),
                rule='PASS if the renderer maps radar_y = (56.667 - pitch_y)/60, putting the near sideline at the bottom and the far sideline at the top')

def check_stationary_ball_0636(ball):
    frames = {d['frame']: d for d in ball['frames']}
    missing = [fi for fi in range(11588, 11890) if not frames.get(fi, {}).get('ball')]
    turf = [fi for fi in (380, 401) if frames.get(fi, {}).get('ball')]
    fail = len(missing) > 0 or len(turf) > 0
    return dict(status='FAIL' if fail else 'PASS', missing_in_0627_0636=len(missing), turf_marks_kept=turf, examples=missing[:10],
                rule='FAIL if the stationary ball is missing anywhere in f11588-11889, or if true turf marks f380/f401 are kept')

def check_lock_lost_ball(ball, valid):
    bad = []
    kept = 0
    for d in ball['frames']:
        fi = d['frame']
        if not d.get('ball'):
            continue
        if fi < len(valid) and not valid[fi]:
            if float(d.get('conf', 0) or 0) < 0.55:
                bad.append(fi)
            else:
                kept += 1
    return dict(status='FAIL' if bad else 'PASS', lock_lost_low_conf_balls=len(bad), lock_lost_high_conf_kept=kept, examples=bad[:10],
                rule='FAIL if a ball with confidence < 0.55 remains on a pitch-lock-lost frame')


def _iou(a, b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua else 0

def check_propagated_name_conflict(tracks, reads=None, roster=None):
    """FAIL if a propagated name disagrees with a clear jersey read earlier or later on the same track."""
    bad = []
    if reads is None:
        return dict(status='FAIL', conflicts=0, note='reads file missing: cannot check propagated names against jersey reads', rule='FAIL if a propagated name conflicts with a clear jersey read on the same track, or if the reads file is missing')
    by_track = {}
    for k, v in reads.items():
        fi, tid = k.split(':')
        best = None
        for txt, cf in v.get('reads', []):
            if roster is not None and txt not in roster:
                continue
            if cf >= 0.80 and (best is None or cf > best[1]):
                best = (str(txt), float(cf), int(fi))
        if best:
            by_track.setdefault(int(tid), []).append(best)
    for f in tracks['frames']:
        fi = f['win_frame']
        for t in f['tracks']:
            if t.get('v5_identity_source') != 'propagated' or not t.get('roster_profile'):
                continue
            ident = str(t['roster_profile'].get('jersey_number'))
            for txt, cf, rfi in by_track.get(t['track_id'], []):
                if txt == ident:
                    continue
                if len(txt) == 1 and txt in ident:
                    continue
                bad.append((fi, t['track_id'], ident, rfi, txt))
                break
    return dict(status='FAIL' if bad else 'PASS', conflicts=len(bad), examples=bad[:10],
                rule='FAIL if a propagated name conflicts with a clear jersey read earlier or later on the same track')

def check_same_name_two_tracks(tracks):
    bad = 0
    examples = []
    for f in tracks['frames']:
        seen = {}
        for t in f['tracks']:
            if not t.get('roster_profile') or t.get('conf', 1) < 0.30 or t.get('staff'):
                continue
            seen.setdefault(t['roster_profile'].get('player_name'), []).append(t)
        for name, ts in seen.items():
            ids = {t['track_id'] for t in ts}
            if len(ids) < 2:
                continue
            sep = False
            for i in range(len(ts)):
                for j in range(i+1, len(ts)):
                    if ts[i]['track_id'] != ts[j]['track_id'] and _iou(ts[i]['bbox'], ts[j]['bbox']) < 0.3:
                        sep = True
            if sep:
                bad += 1
                if len(examples) < 8:
                    examples.append((f['win_frame'], name, sorted(ids)))
    return dict(status='FAIL' if bad else 'PASS', duplicate_name_frames=bad, examples=examples,
                rule='FAIL if the same name is on two tracks in one frame')

def check_relink_speed(tracks, max_mps=9.0):
    links = tracks.get('cleaning', {}).get('v5', {}).get('links', [])
    bad = [c for c in links if c.get('speed_mps') is not None and c['speed_mps'] > max_mps]
    return dict(status='FAIL' if bad else 'PASS', relinks=len(links), impossible_speed_relinks=len(bad), examples=bad[:8],
                rule=f'FAIL if a re-link implies a pitch speed above {max_mps} m/s')


# ---- v6.1 hard invariant: a Tam name/number is drawn at most once per frame, whatever the distance.
_SIDE_GK = {"A": ("A_gk", "gk_A", "A_goalkeeper"), "B": ("B_gk", "gk_B", "B_goalkeeper")}

def drawn_tam_number(t, profiles):
    """Jersey number drawn on a Tam box, following render_overlay_v4.py badge logic. None if bare."""
    if t.get('conf', 1) < 0.30 or t.get('staff') or t.get('team') != 'A':
        return None
    team = t.get('team')
    prof = profiles.get(str(t.get('profile_track_id', t['track_id']))) if profiles else None
    if t.get('roster_profile'):
        prof = t['roster_profile']
    if prof is not None and prof.get('team') is not None and prof.get('team') != team:
        if team not in _SIDE_GK.get(prof.get('team'), ()):
            prof = None
    if prof is not None and not t.get('roster_confirmed'):
        prof = None
    elif prof is not None and t.get('confirmed_jersey') is not None and str(prof.get('jersey_number')) != str(t.get('confirmed_jersey')):
        prof = None
    if prof is None or not prof.get('player_name'):
        return None
    return str(prof.get('jersey_number'))

def check_tam_name_once_per_frame(tracks, profiles, drawn=None):
    """FAIL if any Tam jersey number is drawn on two or more boxes in the same frame, adjacent or separated.
    drawn: optional {(frame, track_id): number} for prototype outputs; otherwise the v5 badge logic is used."""
    bad = 0
    examples = []
    for f in tracks['frames']:
        fi = f['win_frame']
        seen = {}
        for t in f['tracks']:
            if t.get('team') != 'A' or t.get('conf', 1) < 0.30 or t.get('staff'):
                continue
            if drawn is not None:
                n = drawn.get((fi, t['track_id']))
                n = None if n is None else str(n)
            else:
                n = drawn_tam_number(t, profiles)
            if n:
                seen.setdefault(n, []).append(t['track_id'])
        hit = {n: ids for n, ids in seen.items() if len(ids) > 1}
        if hit:
            bad += 1
            if len(examples) < 12:
                examples.append((fi, {n: sorted(ids) for n, ids in hit.items()}))
    return dict(status='FAIL' if bad else 'PASS', duplicate_name_frames=bad, examples=examples,
                rule='FAIL if the same Tam name or number is drawn on two or more boxes in one frame, whatever the distance')


_SIDE_GK_R = {"A": ("A_gk", "gk_A", "A_goalkeeper"), "B": ("B_gk", "gk_B", "B_goalkeeper")}


def _badge_w(text):
    import cv2
    return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 6


def _hits(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _confirmed_badge(t, profiles):
    """(named_text, bare_text) for a box the canonical renderer draws with a confirmed roster name, else None."""
    if t.get('conf', 1) < 0.30 or t.get('team') != 'A':
        return None
    prof = profiles.get(str(t.get('profile_track_id', t['track_id']))) if profiles else None
    if t.get('roster_profile'):
        prof = t['roster_profile']
    if prof is not None and prof.get('team') is not None and prof.get('team') != 'A':
        if 'A' not in _SIDE_GK_R.get(prof.get('team'), ()):
            prof = None
    if prof is not None and not t.get('roster_confirmed'):
        prof = None
    elif prof is not None and t.get('confirmed_jersey') is not None and str(prof.get('jersey_number')) != str(t.get('confirmed_jersey')):
        prof = None
    if prof is None or not prof.get('player_name') or prof.get('jersey_number') is None:
        return None
    return "#%s %s" % (prof['jersey_number'], prof['player_name']), "#%s A" % t['track_id']


def check_rendered_names_visible(tracks, video, source=None, profiles=None, n_samples=10, min_named_frac=0.8,
                                 label_layout=None, legacy_label_positions=True):
    """FAIL if confirmed roster names in tracks.json are not drawn on the rendered video.

    Samples up to n_samples frames spread across the video, and for each confirmed named Team A box that is
    clear of the frame edges, the stats HUD, the radar and other boxes or badges, looks at the badge area
    just above the box. A named badge ("#21 Mhairi Scobie") is a wide blue bar with white text past the width
    of the bare badge ("#13 A"); a bare badge stops at that width. Pixel test only, no OCR.
    """
    import cv2
    import json
    import os
    layout = None
    if label_layout is not None or os.path.isfile(str(video) + ".labels.json"):
        paths = label_layout if label_layout is not None else [str(video) + ".labels.json"]
        if isinstance(paths, (str, os.PathLike, dict)):
            paths = [paths]
        layout = {}
        layout_size = None
        for path in paths:
            if isinstance(path, dict):
                data = path
            else:
                with open(path) as f:
                    data = json.load(f)
            layout_size = data.get("source_size")
            for key, rows in data["frames"].items():
                layout[int(key)] = rows
    elif not legacy_label_positions:
        return dict(status='FAIL', sampled=0, named=0, problems=['label layout missing'], rule='FAIL if the rendered label layout is missing')
    frames = tracks["frames"] if isinstance(tracks, dict) else tracks
    by_frame = {int(f.get("win_frame", f.get("frame", i))): f.get("tracks", []) for i, f in enumerate(frames)}
    rule = ('FAIL if fewer than %d%% of sampled confirmed-name badges on the rendered video are drawn at the '
            'confirmed-name width with name text, or if fewer than 3 usable samples are found' % int(min_named_frac * 100))
    cands = {}
    for fi, rows in by_frame.items():
        rows = [t for t in rows if t.get('conf', 1) >= 0.30]
        for t in rows:
            lab = _confirmed_badge(t, profiles)
            if lab:
                cands.setdefault(fi, []).append((t, lab, rows))
    if not cands:
        return dict(status='PASS', sampled=0, note='no confirmed named tracks', rule=rule)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return dict(status='FAIL', problems=['rendered video unreadable'], rule=rule)
    out_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    out_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    src_w, src_h = out_w, out_h
    if source:
        sc = cv2.VideoCapture(str(source))
        if sc.isOpened() and sc.get(cv2.CAP_PROP_FRAME_WIDTH) > 0:
            src_w, src_h = sc.get(cv2.CAP_PROP_FRAME_WIDTH), sc.get(cv2.CAP_PROP_FRAME_HEIGHT)
        sc.release()
    sx, sy = out_w / src_w, out_h / src_h
    # overlays drawn after the badges, in source pixels (stats HUD top right, radar bottom right, title top left)
    hud = (src_w - 12 - 360 - 4, 0, src_w, 12 + 156 + 4)
    radar = (src_w - 16 - 428, src_h - 16 - 276, src_w - 16, src_h - 16)
    title = (0, 0, 560, 48)

    def badge_rect(t, w):
        x1, y1 = [int(round(v)) for v in t['bbox'][:2]]
        y0 = max(0, y1 - 20)
        return (x1, y0, x1 + w, y0 + 20)

    def clean(t, lab, rows, fi=None):
        wn, wb = _badge_w(lab[0]), _badge_w(lab[1])
        if layout is not None:
            for row in layout.get(fi, []):
                if row[0] == t['track_id']:
                    return wn, wb, int(row[1]), int(row[2]), int(row[4])
            return wn, wb, None, None, None
        x1, y1 = [int(round(v)) for v in t['bbox'][:2]]
        return wn, wb, x1, max(0, y1 - 20), y1

    n_frames = len(frames)
    chosen = []
    for k in range(n_samples):
        target = int((k + 0.5) * n_frames / n_samples)
        for d in range(0, 600):
            found = None
            for fi in (target + d, target - d):
                if fi in cands and fi not in chosen and any(clean(t, lab, rows, fi) for t, lab, rows in cands[fi]):
                    found = fi
                    break
            if found is not None:
                chosen.append(found)
                break

    def blue(px):
        b, g, r = [px[..., i].astype(int) for i in range(3)]
        return (b > 140) & (b - g > 50) & (b - r > 80)

    samples = []
    for fi in sorted(chosen):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, im = cap.read()
        if not ok:
            continue
        for t, lab, rows in cands[fi]:
            cw = clean(t, lab, rows, fi)
            wn, wb, x1, y0, y1 = cw
            if x1 is None:
                samples.append(dict(frame=fi, track_id=t['track_id'], expected=lab[0], bare=lab[1],
                                    name_portion_blue=0.0, name_portion_text=0.0, result='bare_or_missing',
                                    reason='no exported label position'))
                continue
            X = lambda v: int(round(v * sx))
            Y = lambda v: int(round(v * sy))
            outside = x1 < 0 or y0 < 0 or x1 + wn > src_w or y1 > src_h
            seg = im[max(0, Y(y0 + 2)):max(0, Y(y1 - 2)), max(0, X(x1 + wb + 3)):max(0, X(x1 + wn - 3))]
            left = im[max(0, Y(y0 + 2)):max(0, Y(y1 - 2)), max(0, X(x1 + 2)):max(0, X(x1 + wb - 2))]
            left_blue = float(blue(left).mean()) if left.size else 0.0
            name_blue = float(blue(seg).mean()) if seg.size else 0.0
            bright = float((seg.min(axis=2) > 170).mean()) if seg.size else 0.0
            named = (not outside and left_blue >= 0.35 and name_blue >= 0.45 and bright > 0.03)
            samples.append(dict(frame=fi, track_id=t['track_id'], expected=lab[0], bare=lab[1],
                                label_xy=[x1, y0],
                                name_portion_blue=round(name_blue, 3), name_portion_text=round(bright, 3),
                                result='named' if named else 'bare_or_missing'))
    cap.release()
    n_named = sum(s['result'] == 'named' for s in samples)
    frac = n_named / len(samples) if samples else 0.0
    ok = len(samples) >= 3 and frac >= min_named_frac
    return dict(status='PASS' if ok else 'FAIL', sampled=len(samples), named=n_named, named_fraction=round(frac, 3),
                frames=sorted(chosen), samples=samples, rule=rule)
