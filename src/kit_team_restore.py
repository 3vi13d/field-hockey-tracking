"""Restore the opposition team on unnamed team A tracks when two kit checks agree.

An early brightness-only torso split can relabel an opposition player as team A. A track goes
back to team B only when the earlier whole-kit classifier called nearly all of its boxes B and the
learned per-game kit model also calls its clean colour samples B. Named tracks are left alone.

The evidence is built offline into a small lookup:
  kit_team_restore.py ROOT --tracks T --raw-tracks R --raw-teams RT --bands CLEAN --scale-bands B
      --model M --homography H --out NAME
"""
import argparse
import json
import os
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asymmetric_kit_assignment import Kits, as_float, bbox_key, clear_name, decide
from seeded_team_assignment import learned_scale

MIN_CONF = 0.30
VOTE_SHARE = 0.9
STEP = 5


def visible(t):
    return t.get('conf', 1) >= MIN_CONF and not t.get('staff')


def build_lookup(tracks, raw_tracks, raw_teams, rows, kits):
    """Earlier kit votes and clean-sample kit scores for tracks the earlier classifier called B."""
    earlier = {}
    for i, f in enumerate(raw_tracks['frames']):
        fi = f.get('win_frame', i)
        for t, lab in zip(f['tracks'], raw_teams['teams'][i]):
            earlier[fi, bbox_key(t['bbox'])] = lab
    votes = defaultdict(Counter)
    for f in tracks['frames']:
        fi = f['win_frame']
        for t in f['tracks']:
            if visible(t):
                lab = earlier.get((fi, bbox_key(t['bbox'])))
                if lab is not None:
                    votes[t['track_id']][lab] += 1
    cand = {tid: dict(v) for tid, v in votes.items() if v['B'] >= VOTE_SHARE * sum(v.values())}
    tid = rows[:, 1].astype(int)
    keep = np.flatnonzero(np.isin(tid, list(cand)))
    keep = keep[np.lexsort((rows[keep, 0], tid[keep]))]
    R = rows[keep]
    fi = R[:, 0].astype(int)
    S = kits.scores(R[:, 4:13].astype(float).reshape(-1, 3, 3), fi)
    out = {}
    ids, st = np.unique(tid[keep], return_index=True)
    for t, a, b in zip(ids.tolist(), st.tolist(), st[1:].tolist() + [len(keep)]):
        out[t] = dict(votes=cand[t], frames=fi[a:b:STEP], scores=S[a:b:STEP])
    return out


def restore(T, D, lookup):
    """Set agreeing unnamed team A tracks to team B in place and return what changed."""
    drawn = D['drawn']
    boxes = defaultdict(list)
    for f in T['frames']:
        fi = f['win_frame']
        for t in f['tracks']:
            tid = t['track_id']
            if tid in lookup:
                boxes[tid].append((fi, t))
    changed = []
    for tid, L in boxes.items():
        if any(t.get('team') != 'A' for _, t in L):
            continue
        if any(drawn.get((fi, tid)) is not None for fi, _ in L):
            continue
        shown = [fi for fi, t in L if visible(t)]
        if not shown:
            continue
        e = lookup[tid]
        votes = e['votes']
        if votes.get('B', 0) < VOTE_SHARE * sum(votes.values()):
            continue
        if decide('A', e['scores'], e['frames'], votes) != 'B':
            continue
        for _, t in L:
            t['kit_team_from'] = 'A'
            t['team'] = 'B'
            if t.get('roster_confirmed') or t.get('confirmed_jersey'):
                clear_name(t)
        changed.append(dict(tid=int(tid), boxes=len(shown), start=int(shown[0]), end=int(shown[-1])))
    return sorted(changed, key=lambda c: c['tid'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root')
    for k in ('tracks', 'raw-tracks', 'raw-teams', 'bands', 'scale-bands', 'model', 'homography', 'out'):
        ap.add_argument('--' + k, required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.abspath(a.root))
    import safe_output as wg
    wg.set_run_dir(os.environ.get('FHT_RUN_DIR') or wg.new_run_dir(os.path.abspath(a.root), 'kit_team_lookup'))
    load = lambda p: json.load(open(p))
    scale = learned_scale(np.load(a.scale_bands)['rows'][:, 4:13].astype(float).reshape(-1, 3, 3))
    kits = Kits(as_float(load(a.model)['windows']), scale, float(np.load(a.homography)['fps']))
    lookup = build_lookup(load(a.tracks), load(a.raw_tracks), load(a.raw_teams), np.load(a.bands)['rows'], kits)
    wg.dump_pickle(lookup, wg.out_path(a.out), protocol=pickle.HIGHEST_PROTOCOL)
    print(a.out, len(lookup))


if __name__ == '__main__':
    main()
