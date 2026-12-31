import sys as _wg_sys, os as _wg_os
_wg_sys.path.insert(0, _wg_os.path.abspath(_wg_os.path.join(_wg_os.path.dirname(_wg_os.path.abspath(__file__)), '..')))
import safe_output as wg
wg.begin_run(_wg_os.path.abspath(_wg_os.path.join(_wg_os.path.dirname(_wg_os.path.abspath(__file__)), '..')), 'v6_9_cache')
"""Offline cache for v6.9: compact track index with boxes and team, homography, digit reads."""
import json, pickle
import sys
sys.path.insert(0, _wg_os.path.abspath(_wg_os.path.join(_wg_os.path.dirname(_wg_os.path.abspath(__file__)), '..', 'src')))
from ocr_confusion import cache_reads
P = json.load(open('_pipeline/player_profiles.json'))['tracks']
ROSTER = {str(v['jersey_number']) for v in P.values() if v.get('player_name') and v.get('jersey_number') is not None}
import numpy as np
T = json.load(open(wg.in_path('v5/tracks_cleaned_v5.json')))
F = {}
for f in T['frames']:
    F[f['win_frame']] = {t['track_id']: {'bbox': t['bbox'], 'team': t.get('team'), 'staff': t.get('staff')} for t in f['tracks']}
H = np.load('_pipeline/pitch_H.npz')
R = json.load(open(wg.in_path('v4/ocr_A_reads_every_frame.json')))
reads = {}
for k, v in R.items():
    fi, tid = k.split(':')
    rr = cache_reads(v.get('reads', []), ROSTER)
    if rr:
        reads[(int(tid), int(fi))] = rr
wg.dump_pickle({'F': F, 'Hm': H['H_img_to_pitch_m'], 'valid': H['valid_mask']}, wg.out_path('track_index.pkl'), protocol=pickle.HIGHEST_PROTOCOL)
wg.dump_pickle(reads, wg.out_path('digit_reads.pkl'), protocol=pickle.HIGHEST_PROTOCOL)
print('ok', len(F), len(reads))

# Precomputed pitch position (metres) and edge flag for every track box, plus per-frame
# lists of unnamed-candidate Tam boxes. Runtime v6.9 reads this instead of the 25 MB index.
PP = {}
EDGE = {}
for fi, ts in F.items():
    for tid, t in ts.items():
        b = t['bbox']
        if H['valid_mask'][fi]:
            q = H['H_img_to_pitch_m'][fi] @ np.array([(b[0] + b[2]) / 2.0, b[3], 1.0])
            PP[(fi, tid)] = (float(q[0] / q[2]), float(q[1] / q[2]))
        EDGE[(fi, tid)] = bool(b[0] <= 12 or b[2] >= 1920 - 12)
TEAM = {fi: {tid: (t.get('team'), bool(t.get('staff'))) for tid, t in ts.items()} for fi, ts in F.items()}
wg.dump_pickle({'pitch': PP, 'edge': EDGE, 'team': TEAM}, wg.out_path('pitch_cache.pkl'), protocol=pickle.HIGHEST_PROTOCOL)
print('pitch cache', len(PP))
