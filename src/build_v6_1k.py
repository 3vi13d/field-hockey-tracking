"""Build v6.1k drawn names: v6.1 with the refined kit score in the colour split.

Usage: build_v6_1k.py [--root ROOT] [--tracks T] [--reads R] [--profiles P] [--kit K] [--run-dir DIR]
Input paths are relative to ROOT, which defaults to the current folder.
"""
import argparse, json, os, sys, time
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safe_output as wg
from split_tracks import (gap_cuts, jump_cuts, appearance_cuts, number_cuts, apply_cuts,
                          name_piece, CLEAN, estimate_scene_motion)

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument('--root', default='.')
ap.add_argument('--tracks', default='v5/tracks_cleaned_v5.json')
ap.add_argument('--reads', default='v4/ocr_A_reads_every_frame.json')
ap.add_argument('--profiles', default='_pipeline/player_profiles.json')
ap.add_argument('--kit', default='v6_1k/work/kit_v2_A.json')
ap.add_argument('--run-dir', default=None)
ap.add_argument('--overwrite', action='store_true')
args = ap.parse_args()
ROOT = os.path.abspath(args.root)
wg.begin_run(ROOT, 'v6_1k', argv=[sys.argv[0]] + (['--run-dir', args.run_dir] if args.run_dir else [])
             + (['--overwrite'] if args.overwrite else []))
at = lambda p: os.path.join(ROOT, p)

t0 = time.perf_counter()
T = json.load(open(wg.in_path(at(args.tracks))))
R = json.load(open(wg.in_path(at(args.reads))))
P = json.load(open(at(args.profiles)))['tracks']
ROSTER = {str(v['jersey_number']) for v in P.values() if v.get('player_name') and v.get('jersey_number') is not None}
TL = json.load(open(at(args.kit)))

obs = defaultdict(list)  # tid -> [(fi, bbox, conf)]
allt = defaultdict(dict)
for f in T['frames']:
    fi = f['win_frame']
    for t in f['tracks']:
        if t.get('staff'):
            continue
        bb = t['bbox']
        allt[t['track_id']][fi] = ((bb[0] + bb[2]) / 2.0, bb[3])
        if t.get('team') == 'A':
            obs[t['track_id']].append((fi, bb, t.get('conf', 1)))

scene = estimate_scene_motion(allt)

reads = defaultdict(list)
for k, v in R.items():
    fi, tid = k.split(':')
    reads[(int(tid), int(fi))] = v

torso = defaultdict(list)
for k, v in TL.items():
    fi, tid = k.split(':')
    torso[int(tid)].append((int(fi), float(v[0])))
for tid in torso:
    torso[tid].sort()

def full_reads(tid, fi, thr):
    out = []
    for txt, cf in (reads.get((tid, fi)) or {}).get('reads', []):
        txt = str(txt)
        if txt.isdigit() and len(txt) == 2 and txt in ROSTER and cf >= thr:
            out.append((txt, cf))
    return out

pieces = []
split_log = []
for tid, rows in obs.items():
    rows.sort(key=lambda r: r[0])
    frames = [r[0] for r in rows]
    feet = {r[0]: ((r[1][0] + r[1][2]) / 2.0, r[1][3]) for r in rows}
    heights = {r[0]: (r[1][3] - r[1][1]) for r in rows}
    cuts = []
    cuts += gap_cuts(frames)
    cuts += jump_cuts(frames, feet, heights, scene)
    cuts += appearance_cuts(torso.get(tid, []))
    clean = []
    for fi in frames:
        for n, cf in full_reads(tid, fi, CLEAN):
            clean.append((fi, n))
    cuts += number_cuts(clean)
    parts = apply_cuts(frames, cuts)
    if len(parts) > 1:
        split_log.append(dict(tid=tid, n_pieces=len(parts), cuts=cuts,
                              pieces=[[p[0], p[-1], len(p)] for p in parts]))
    for p in parts:
        pieces.append(dict(tid=tid, start=p[0], end=p[-1], frames=p))

piece_of = {}
for i, s in enumerate(pieces):
    for fi in s['frames']:
        piece_of[(s['tid'], fi)] = i

drawn = {}
names = {}
clean_support = {}
for i, s in enumerate(pieces):
    votes = Counter()
    clean_frames = defaultdict(list)
    for fi in s['frames']:
        for txt, cf in full_reads(s['tid'], fi, 0.55):
            votes[txt] += cf
        for txt, cf in full_reads(s['tid'], fi, CLEAN):
            clean_frames[txt].append(fi)
    ident = name_piece(votes, clean_frames)
    names[i] = ident
    clean_support[i] = {k: len(v) for k, v in clean_frames.items()}
    if ident:
        for fi in s['frames']:
            drawn[(fi, s['tid'])] = (ident, 'piece_confirmed')

# once-per-frame, any distance
conf_at = {}
for tid, rows in obs.items():
    for fi, bb, cf in rows:
        conf_at[(fi, tid)] = cf
byframe = defaultdict(lambda: defaultdict(list))
for (fi, tid), (num, src) in drawn.items():
    byframe[fi][num].append(tid)
dups_before = 0
drops = 0
for fi, m in byframe.items():
    for num, tids in m.items():
        if len(tids) < 2:
            continue
        dups_before += 1
        def strength(tid):
            i = piece_of[(tid, fi)]
            return (clean_support[i].get(num, 0), conf_at.get((fi, tid), 0))
        ranked = sorted(tids, key=strength, reverse=True)
        if strength(ranked[0]) == strength(ranked[1]):
            for tid in ranked:
                if (fi, tid) in drawn:
                    del drawn[(fi, tid)]
                    drops += 1
        else:
            for tid in ranked[1:]:
                del drawn[(fi, tid)]
                drops += 1

dups_after = 0
seen = defaultdict(lambda: defaultdict(int))
for (fi, tid), (num, src) in drawn.items():
    seen[fi][num] += 1
for fi, m in seen.items():
    if any(v > 1 for v in m.values()):
        dups_after += 1

wall = time.perf_counter() - t0
reasons = Counter(c['reason'] for s in split_log for c in s['cuts'])
out = dict(drawn=drawn, pieces=pieces, piece_of=piece_of, names=names, split_log=split_log,
           clean_support=clean_support, dups_before=dups_before, dups_after=dups_after, drops=drops,
           wall_s=wall, reasons=dict(reasons))
wg.dump_pickle(out, wg.out_path('v6_1k_drawn.pkl'))
summary = dict(pieces=len(pieces), named_pieces=sum(1 for v in names.values() if v),
               drawn_boxes=len(drawn), tracks_split=len(split_log), cut_reasons=dict(reasons),
               dup_frames_before_invariant=dups_before, dup_frames_after=dups_after, drops=drops,
               wall_s=round(wall, 2))
wg.dump_json(summary, wg.out_path('build_summary.json'), indent=1)
print(json.dumps(summary))
