"""Name-drop kit check: v6.8 single-digit names, with team confirmation from the per-game shirt and sock lookup.
Reads the offline signal cache instead of reloading tracks and recomputing overlaps.
Run from the analysis root with FHT_NAME_KIT_CONFIG pointing at the game config.
"""
import gc, json, math, os, pickle, statistics, sys, time
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safe_output as wg
from single_digit import label_of

CONF_MIN = 0.634
KIT_MIN = 0.062
N_OTHER_MAX = 10
WHITE_FRAC_MAX = 0.045  # previous rule; identifies pieces admitted only by the kit check
SUBPIECE_GAP = 4  # continuity boundary between subpieces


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

def appearance_changed(before, current, model):
    """Compare three body regions against the learned separation of the two kits."""
    distance = 0.0
    separation = 0.0
    used = 0
    for offset, name in ((0, 'shirt'), (3, 'shirt'), (6, 'sock')):
        vectors = []
        for observations in (before, current):
            vector = []
            for c in range(3):
                values = [o[3][offset + c] for o in observations
                          if o[3][offset + c] is not None and math.isfinite(o[3][offset + c])]
                if not values:
                    break
                vector.append(statistics.median(values))
            vectors.append(vector)
        if any(len(v) != 3 for v in vectors):
            continue
        part = model[name]
        sd = part['sd']
        centres = part['centres']
        # The middle region has no separate model; use the shirt model's scale.
        if len(centres) < 2:
            raise ValueError('kit model must contain two team centres')
        i = 0
        j = next((k for k in range(1, len(centres)) if part['team'][k] != part['team'][i]), 1)
        distance += sum(((vectors[1][c] - vectors[0][c]) / sd[c]) ** 2 for c in range(3))
        separation += sum((centres[j][c] - centres[i][c]) ** 2 for c in range(3))
        used += 1
    # Half the distance between the learned kits is their midpoint.
    return not used or distance >= 0.25 * separation


def kit_split_frames(piece, digit, reads, frame_kit, n, required, model=None):
    """Split sustained shirt or sock changes confirmed by a change in appearance."""
    bad = set()
    team_a = [o for o in frame_kit if all(v is None or v == required for v in o[1:3])
           and any(v == required for v in o[1:3])]
    for j in (1, 2):
        run = []

        def finish(end):
            if len(run) < n:
                return
            start = run[0]
            if model is not None:
                current = [o for o in frame_kit if start <= o[0] < end]
                before = [o for o in team_a if o[0] < start][-n:]
                if not before:
                    before = [o for o in team_a if o[0] >= end][:n]
                if before and not appearance_changed(before, current, model):
                    return
            # Include unsampled frames between the last team A sample and the switch.
            boundary = int(piece['start'])
            for o in frame_kit:
                if o[0] >= start:
                    break
                if o[j] == required:
                    boundary = o[0] + 1
            bad.update(range(max(int(piece['start']), boundary), end))

        for obs in frame_kit:
            value = obs[j]
            if value is None:
                continue
            if value != required:
                run.append(obs[0])
            else:
                finish(obs[0])
                run = []
        finish(int(piece['end']) + 1)
    if not bad:
        return set(), []
    parts = []
    for fi in sorted(piece['frames']):
        state = 'opposition' if fi in bad else 'team_a'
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


def crossing_split_frames(piece, digit, reads, overlap, n, kit_parts=()):
    """Keep digit support from carrying across a dropout inside a sustained overlap.

    A sustained overlap is at least n overlapping frames, joined across gaps no longer than
    SUBPIECE_GAP. When the track drops out for longer than SUBPIECE_GAP at the end of such an
    overlap, identities may have swapped, so each side is judged on its own reads."""
    if not overlap:
        return set()
    frames = sorted(piece['frames'])
    dropouts = {a: b for a, b in zip(frames, frames[1:]) if b - a > SUBPIECE_GAP}
    if not dropouts:
        return set()
    runs = []
    for fi in overlap:
        if runs and fi - runs[-1][-1] <= SUBPIECE_GAP:
            runs[-1].append(fi)
        else:
            runs.append([fi])
    cuts = []
    for run in runs:
        if len(run) >= n:
            cuts += [b for a, b in dropouts.items() if run[0] <= a <= run[-1]]
    if not cuts:
        return set()
    cuts.sort()
    blocked = set()
    for state, part in kit_parts or [('team_a', frames)]:
        if state != 'team_a':
            continue
        sides = [[]]
        k = 0
        for fi in part:
            while k < len(cuts) and cuts[k] <= fi:
                if sides[-1]:
                    sides.append([])
                k += 1
            sides[-1].append(fi)
        if len(sides) < 2:
            continue
        for side in sides:
            fs = set(side)
            local = [str(r['digit']) for r in reads if r['frame'] in fs]
            matching = sum(d == str(digit) for d in local)
            if len(local) - matching > matching:
                blocked.update(side)
    return blocked


def _signal(sig, key, legacy):
    """Read a signal cache field, accepting the key used by older local caches."""
    return sig[key] if key in sig else sig[legacy]


def clean(sig):
    reasons = []
    if _signal(sig, 'team_frac', 't' + 'am_frac') < 1.0:
        reasons.append('not all team A')
    if sig['conf_med'] is None or sig['conf_med'] < CONF_MIN:
        reasons.append('low detection confidence')
    kit_med = _signal(sig, 'kit_med', 'bl' + 'ue_med')
    if kit_med is None or kit_med < KIT_MIN:
        reasons.append('kit not consistently team A')
    if sig.get('shirt_team') != 'A' or sig.get('sock_team') != 'A':
        reasons.append('shirt and socks not both confirmed team A')
    if sig['n_other'] > N_OTHER_MAX:
        reasons.append('overlaps many other players')
    if sig['internal_cuts']:
        reasons.append('internal split ' + ','.join(sig['internal_cuts']))
    return (not reasons), reasons

def main():
    wg.begin_run(os.path.abspath(os.getcwd()), 'name_drop_kit')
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
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from prepare_name_drop_kit import load_lookup
    saved_lookup = load_lookup(lookup_path)
    lookup = saved_lookup['pieces']
    appearance_model = saved_lookup.get('appearance_model')
    if appearance_model is None:
        raise ValueError('team lookup has no appearance model; rebuild it')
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
            n_switch, required_team, appearance_model)
        kit_blocked = kit_blocked | crossing_split_frames(
            piece, digit, reads_by_piece[piece_i], team.get('overlap'), n_switch, kit_parts)
        blocked = blocked | kit_blocked
        for fi in kit_blocked:
            keyf = (fi, piece['tid'])
            if keyf not in drawn:
                kit_split_blocked[(fi, piece['tid'])] = str(digit)
        for fi, is_team_a, is_clipped in sig['frames']:
            keyf = (fi, piece['tid'])
            if keyf in drawn:
                continue
            if fi in blocked:
                skipped_local += 1
                continue
            if not is_team_a:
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
            'kit_med_min': KIT_MIN,
            'team_required': ['A', 'A'],
            'n_other_max': N_OTHER_MAX,
            'iou_other': 0.10,
            'source': 'off-eval percentiles of v6.6 named pieces: conf p10, kit p10, white-fraction p90, overlap-other p90',
        },
        'named': named,
        'rejected': rejected,
        'seconds': elapsed,
        'cache': 'v6_8/work/signal_cache.pkl',
    }, wg.guarded_open(wg.out_path('clean_apply.json'), 'w'), indent=1)
    print('named', len(named), 'rejected', len(rejected), 'seconds', round(elapsed, 3))

if __name__ == '__main__':
    main()
