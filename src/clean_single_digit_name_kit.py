import sys as _wg_sys, os as _wg_os
_wg_sys.path.insert(0, _wg_os.path.abspath(_wg_os.getcwd()))
import safe_output as wg
wg.begin_run(_wg_os.path.abspath(_wg_os.getcwd()), 'name_drop_kit')
"""Name-drop kit check: v6.8 single-digit names, with team confirmation from the per-game shirt and sock lookup.
Reads the offline signal cache instead of reloading tracks and recomputing overlaps.
"""
import gc, json, os, pickle, time
from collections import defaultdict
import sys
sys.path.insert(0, 'v6_6')
from single_digit import label_of

CONF_MIN = 0.634
BLUE_MIN = 0.062
N_OTHER_MAX = 10
WHITE_FRAC_MAX = 0.045  # previous rule; identifies pieces admitted only by the kit check
SUBPIECE_GAP = 4  # same continuity boundary as kit_piece_scope.subdivide


def unsupported_frames(piece, digit, reads):
    """Frames in continuous subpieces where this digit was never read."""
    parts = []
    for fi in sorted(piece['frames']):
        if not parts or fi - parts[-1][-1] > SUBPIECE_GAP:
            parts.append([])
        parts[-1].append(fi)
    supported = {r['frame'] for r in reads if str(r['digit']) == str(digit)}
    blocked = set()
    for part in parts:
        if supported.isdisjoint(part):
            blocked.update(part)
    return blocked

def kit_split_frames(piece, digit, reads, frame_kit, n, required):
    """Split a piece where either kit band stays opposition for n observed frames."""
    bad = set()
    for j in (1, 2):
        run = []
        for obs in frame_kit:
            value = obs[j]
            if value is None:
                continue
            if value != required:
                run.append(obs[0])
            else:
                if len(run) >= n:
                    bad.update(range(run[0], obs[0]))
                run = []
        if len(run) >= n:
            bad.update(range(run[0], int(piece['end']) + 1))
    if not bad:
        return set(), []
    parts = []
    for fi in sorted(piece['frames']):
        state = 'opposition' if fi in bad else 'Tam'
        if not parts or parts[-1][0] != state:
            parts.append((state, []))
        parts[-1][1].append(fi)
    blocked = set()
    for state, frames in parts:
        fs = set(frames)
        local = [str(r['digit']) for r in reads if r['frame'] in fs]
        matching = sum(d == str(digit) for d in local)
        if state == 'opposition' or len(local) - matching > matching:
            blocked.update(frames)
    return blocked, parts


def clean(sig):
    reasons = []
    if sig['tam_frac'] < 1.0:
        reasons.append('not all Tam')
    if sig['conf_med'] is None or sig['conf_med'] < CONF_MIN:
        reasons.append('low detection confidence')
    if sig['blue_med'] is None or sig['blue_med'] < BLUE_MIN:
        reasons.append('kit not consistently Tam blue')
    if sig.get('shirt_team') != 'A' or sig.get('sock_team') != 'A':
        reasons.append('shirt and socks not both confirmed Tam')
    if sig['n_other'] > N_OTHER_MAX:
        reasons.append('overlaps many other players')
    if sig['internal_cuts']:
        reasons.append('internal split ' + ','.join(sig['internal_cuts']))
    return (not reasons), reasons

def main():
    # The identity stage leaves a large object graph behind; cyclic GC rescans it on every
    # allocation here and costs ~0.4 s. Pause collection for this short step, then restore it.
    gc_was_on = gc.isenabled()
    gc.disable()
    try:
        _run()
    finally:
        if gc_was_on:
            gc.enable()

def _run():
    D = pickle.load(open(wg.in_path('v6_1k/work/v6_1k_drawn.pkl'), 'rb'))
    cache = pickle.load(open('v6_8/work/signal_cache.pkl', 'rb'))
    with open(os.environ['FHT_NAME_KIT_CONFIG']) as f:
        config = json.load(f)
    lookup_path = os.path.join(os.path.dirname(os.path.abspath(os.environ['FHT_NAME_KIT_CONFIG'])), config['team_lookup'])
    lookup = json.load(open(lookup_path))['pieces']
    n_switch = config.get('kit_switch_frames')
    if isinstance(n_switch, bool) or not isinstance(n_switch, int) or n_switch < 1:
        raise ValueError('kit_switch_frames must be a positive integer in the game config')
    required_team = config.get('required_team', 'A')
    enriched = {}
    for key, sig in cache.items():
        piece_i = int(key)
        piece = D['pieces'][piece_i]
        team = lookup.get(str(piece_i)) or {}
        if team and (team['tid'], team['start'], team['end']) != (piece['tid'], piece['start'], piece['end']):
            raise ValueError('team lookup does not match piece ' + str(piece_i))
        enriched[key] = dict(sig, shirt_team=team.get('shirt'), sock_team=team.get('sock'))
    cache = enriched
    reads_by_piece = defaultdict(list)
    with open(wg.in_path('v6_6/work/digit_geometry.json')) as f:
        for r in json.load(f):
            reads_by_piece[r['piece']].append(r)
    t0 = time.perf_counter()
    drawn = dict(D['drawn'])
    by_frame = defaultdict(set)
    for (fi, tid), v in drawn.items():
        lab = label_of(v)
        if lab is not None:
            by_frame[fi].add(lab)
    named, rejected = [], []
    kit_split_blocked = {}
    for key, sig in cache.items():
        piece_i = int(key)
        if D['names'].get(piece_i) not in (None, ''):
            continue
        digit = sig['digit']
        piece = D['pieces'][piece_i]
        ok, reasons = clean(sig)
        if not ok:
            rejected.append({'piece': piece_i, 'tid': piece['tid'], 'digit': digit, 'reasons': reasons, 'signals': {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sig.items() if k not in ('frames', 'digit')}})
            continue
        nset = 0
        skipped_edge = 0
        skipped_clash = 0
        skipped_local = 0
        blocked = set()
        if sig['frac_white'] is not None and sig['frac_white'] > WHITE_FRAC_MAX:
            blocked = unsupported_frames(piece, digit, reads_by_piece[piece_i])
        team = lookup[str(piece_i)]
        if 'frame_kit' not in team:
            raise ValueError('team lookup has no per-frame kit data; rebuild it')
        kit_blocked, kit_parts = kit_split_frames(
            piece, digit, reads_by_piece[piece_i], team['frame_kit'],
            n_switch, required_team)
        blocked = blocked | kit_blocked
        for fi in kit_blocked:
            keyf = (fi, piece['tid'])
            if keyf not in drawn:
                kit_split_blocked[(fi, piece['tid'])] = str(digit)
        for fi, is_tam, is_clipped in sig['frames']:
            keyf = (fi, piece['tid'])
            if keyf in drawn:
                continue
            if fi in blocked:
                skipped_local += 1
                continue
            if not is_tam:
                continue
            if is_clipped:
                skipped_edge += 1
                continue
            if digit in by_frame[fi]:
                skipped_clash += 1
                continue
            drawn[keyf] = (digit, 'single_digit_clean')
            by_frame[fi].add(digit)
            nset += 1
        named.append({'piece': piece_i, 'tid': piece['tid'], 'digit': digit, 'frames_named': nset, 'skipped_edge': skipped_edge, 'skipped_clash': skipped_clash, 'skipped_local': skipped_local, 'unsupported_frames': sorted(blocked), 'start': piece['start'], 'end': piece['end']})
    elapsed = time.perf_counter() - t0
    payload = dict(D)
    payload['drawn'] = drawn
    payload['kit_split_blocked'] = sorted(
        (fi, tid, digit) for (fi, tid), digit in kit_split_blocked.items())
    wg.dump_pickle(payload, wg.out_path('v6_8_drawn.pkl'))
    json.dump({
        'thresholds': {
            'conf_med_min': CONF_MIN,
            'blue_med_min': BLUE_MIN,
            'team_required': ['A', 'A'],
            'n_other_max': N_OTHER_MAX,
            'iou_other': 0.10,
            'source': 'off-eval percentiles of v6.6 named pieces: conf p10, blue p10, white-fraction p90, overlap-other p90',
        },
        'named': named,
        'rejected': rejected,
        'seconds': elapsed,
        'cache': 'v6_8/work/signal_cache.pkl',
    }, wg.guarded_open(wg.out_path('clean_apply.json'), 'w'), indent=1)
    print('named', len(named), 'rejected', len(rejected), 'seconds', round(elapsed, 3))

if __name__ == '__main__':
    main()
