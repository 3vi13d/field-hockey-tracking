import sys as _wg_sys, os as _wg_os
_wg_sys.path.insert(0, _wg_os.path.abspath(_wg_os.path.join(_wg_os.path.dirname(_wg_os.path.abspath(globals().get('__file__') or 'v6_5/score_names.py')), '..')))
import safe_output as wg
wg.begin_run(_wg_os.path.abspath(_wg_os.path.join(_wg_os.path.dirname(_wg_os.path.abspath(globals().get('__file__') or 'v6_5/score_names.py')), '..')), 'score_names')
import json, os, pickle, math
from collections import Counter, defaultdict

LAB = json.load(open('ground_truth/eval_v6_0_segment_labels.json'))['labels']
SEGS = json.load(open('ground_truth/eval_v6_0_segments.json'))['segments']
IDX = {f['win_frame']: {t['track_id']: t for t in f['tracks']} for f in json.load(open('v5/tracks_cleaned_v5.json'))['frames']}
ORIGINAL_GT = json.load(open('ground_truth/identity_gt.json'))
IDENTITY_CORRECTION_FILES = [p for p in [
    os.environ.get('FHT_IDENTITY_CORRECTIONS', ''),
    'ground_truth/identity_gt_corrections_ed_5245_josie_20261229.json',
    '/Users/edcortis/fieldhockey/AI/tam_vs_mc_q1_analysis/ed_5245_josie_correction_20261229_215157/identity_gt_corrections_ed_5245_josie_20261229.json',
] if p and os.path.isfile(p)]

def apply_identity_corrections(gt, paths):
    out = dict(gt)
    items = [dict(x) for x in gt.get('identity', [])]
    by_id = {x.get('id'): i for i, x in enumerate(items)}
    for path in paths:
        with open(path) as f:
            corrections = json.load(f).get('corrections', {})
        for cid, c in corrections.items():
            if cid not in by_id or c.get('truth_number') in (None, ''):
                raise ValueError(f'unknown identity case or missing truth_number: {cid} in {path}')
            entry = dict(items[by_id[cid]])
            for k in ('truth_number', 'truth_name', 'case_type', 'note'):
                if k in c:
                    entry[k] = c[k]
            items[by_id[cid]] = entry
    out['identity'] = items
    return out

GT = apply_identity_corrections(ORIGINAL_GT, IDENTITY_CORRECTION_FILES)

def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [round(100*(c-h), 1), round(100*(c+h), 1)]

def kind(e):
    if e['one_person'] is False:
        return 'mixed'
    if e['tam_outfield'] is False:
        return 'non_tam'
    if e['shirt_number'] is None or e['unreadable']:
        return 'tam_unreadable'
    return 'tam_readable'

def lab_at(drawn, fi, tid):
    t = IDX.get(fi, {}).get(tid)
    if t is None:
        return None, False
    if t.get('conf', 1) < 0.30 or t.get('staff') or t.get('team') != 'A':
        return None, True
    d = drawn.get((fi, tid))
    return (None if d is None else str(d[0] if isinstance(d, tuple) else d)), True

def segment_name(drawn, s):
    labs = []
    for fi in range(s['start'], s['end'] + 1):
        l, present = lab_at(drawn, fi, s['track_id'])
        if present:
            labs.append(l)
    if not labs:
        return None, 'absent', {}
    c = Counter(labs)
    top = c.most_common()
    if top[0][0] is not None and top[0][1] * 2 > len(labs):
        return top[0][0], 'named', dict(c)
    if top[0][0] is None and top[0][1] * 2 > len(labs):
        return None, 'bare', dict(c)
    names = [(n, k) for n, k in top if n is not None]
    if names and names[0][1] * 2 > len(labs):
        return names[0][0], 'named', dict(c)
    return None, 'bare_or_tie', dict(c)

def score(drawn):
    rows = []
    for s in SEGS:
        e = LAB[s['id']]
        name, how, counts = segment_name(drawn, s)
        k = kind(e)
        truth = e['shirt_number']
        verdict = None
        if name is not None:
            if k in ('mixed', 'non_tam'):
                verdict = 'wrong'
            elif k == 'tam_unreadable':
                verdict = 'unscorable_named'
            else:
                verdict = 'correct' if str(name) == str(truth) else 'wrong'
        if name is None and k == 'tam_readable':
            segment_tracks = [IDX.get(fi, {}).get(s['track_id']) for fi in range(s['start'], s['end'] + 1)]
            segment_tracks = [t for t in segment_tracks if t is not None]
            if segment_tracks and all(t.get('staff') and t.get('rules_reason') == 'off pitch' for t in segment_tracks):
                verdict = 'off_pitch'
            else:
                verdict = 'miss'
        rows.append(dict(id=s['id'], track_id=s['track_id'], start=s['start'], end=s['end'], kind=k,
                         truth=truth, drawn=name, verdict=verdict))
    named_scorable = [r for r in rows if r['drawn'] is not None and r['verdict'] in ('correct', 'wrong')]
    misses = [r for r in rows if r['verdict'] == 'miss']
    scorable_n = len(named_scorable) + len(misses)
    correct = [r for r in named_scorable if r['verdict'] == 'correct']
    cov_den = [r for r in rows if r['kind'] == 'tam_readable']
    cov_num = [r for r in cov_den if r['verdict'] == 'correct']
    mixed_named = sum(1 for r in rows if r['kind'] == 'mixed' and r['drawn'] is not None)
    mixed_n = sum(1 for r in rows if r['kind'] == 'mixed')
    return dict(
        scorer_version='unnamed_is_miss_v2',
        metric_definitions=dict(
            precision='Correct names divided by all drawn names on scorable segments; excludes unnamed segments.',
            coverage='Correct names divided by drawn scorable names plus unnamed segments where a name was expected.',
            legacy_coverage='Previous coverage: correct names divided by all readable Tam segments.'),
        misses=[dict(id=r['id'], track=r['track_id'], start=r['start'], truth=r['truth'], drawn=None) for r in misses],
        misses_n=len(misses),
        precision=round(100*len(correct)/len(named_scorable), 1) if named_scorable else None,
        precision_num=len(correct), precision_den=len(named_scorable), precision_ci95=wilson(len(correct), len(named_scorable)),
        coverage=round(100*len(correct)/scorable_n, 1) if scorable_n else None,
        coverage_num=len(correct), coverage_den=scorable_n, coverage_ci95=wilson(len(correct), scorable_n),
        legacy_coverage=round(100*len(cov_num)/len(cov_den), 1) if cov_den else None,
        legacy_coverage_num=len(cov_num), legacy_coverage_den=len(cov_den),
        mixed_named=mixed_named, mixed_n=mixed_n,
        wrong=[dict(id=r['id'], track=r['track_id'], start=r['start'], truth=r['truth'], drawn=r['drawn'], kind=r['kind']) for r in rows if r['verdict']=='wrong'],
        rows=rows,
    )

def drawn_label(drawn, fi, tid):
    d = drawn.get((fi, tid))
    if d is None:
        return None
    return str(d[0] if isinstance(d, tuple) else d)

def unnamed_label(v, tid=None):
    """No name, or the renderer's bare track tag (for example '#61 A')."""
    import re
    if v is None or str(v).strip() in ("", "None"):
        return True
    return tid is not None and bool(re.fullmatch(r"#" + re.escape(str(tid)) + r"\s+[AB]", str(v).strip()))


def score_corrections(drawn):
    results = []
    for x in GT['identity']:
        if x.get('case_type') == 'coverage':
            continue
        cid = x.get('id')
        if x.get('source') != 'ed_correction' and not x.get('case_type'):
            continue
        tid = x.get('track_id')
        frames = list(x.get('frames') or [])
        if cid == 'ed_1143_later_13' and len(frames) == 2:
            frames = list(range(frames[0], frames[1]+1))
        if cid == 'ed_5245_chloe_22' and x.get('span'):
            frames = [x['span'][0]]
        ok = True
        detail = {}
        if x.get('case_type') == 'frame_invariant':
            if cid == 'reg_f2068_at_most_one_21':
                n21 = sum(1 for t in IDX.get(2068, {}).values() if drawn_label(drawn, 2068, t['track_id']) == '21')
                ok = n21 <= 1
                detail = {'n21': n21}
            elif cid == 'reg_double21_clash_once_per_frame':
                bad = 0
                for fi in range(2087, 2105):
                    n21 = sum(1 for t in IDX.get(fi, {}).values() if drawn_label(drawn, 2087 and fi, t['track_id']) == '21')
                    if n21 > 1:
                        bad += 1
                ok = bad == 0 and drawn_label(drawn, 2090, 67) == '21'
                detail = {'frames_with_two_21': bad, 't67_f2090': drawn_label(drawn, 2090, 67)}
            results.append(dict(id=cid, passed=ok, detail=detail))
            continue
        if cid == 'reg_v61_split_1143':
            later = [drawn_label(drawn, fi, 1143) for fi in range(2087, 2391)]
            ok = all(v != '21' for v in later)
            results.append(dict(id=cid, passed=ok, detail={'later21': sum(v == '21' for v in later)}))
            continue
        vals = [drawn_label(drawn, fi, tid) for fi in frames]
        c = Counter(vals)
        if x.get('case_type') == 'correct_name' or cid == 'ed_5245_chloe_22':
            ok = c.get(str(x.get('truth_number')), 0) > 0 and all(v in (str(x.get('truth_number')), None) or v == str(x.get('truth_number')) for v in vals)
            # scored frame must be the truth
            ok = drawn_label(drawn, frames[0], tid) == str(x.get('truth_number'))
        elif x.get('truth_not_number'):
            ok = all(v != str(x['truth_not_number']) for v in vals)
        elif x.get('drawn_label_noted') and str(x.get('drawn_label_noted')).isdigit():
            wrong = str(x['drawn_label_noted'])
            # if noted drawn equals truth, it is a correct-name style
            if wrong == str(x.get('truth_number')):
                ok = drawn_label(drawn, frames[0], tid) == wrong
            else:
                ok = all(v != wrong for v in vals)
        else:
            # bare complaints: pass unless a different wrong name is drawn? They passed while bare.
            ok = all(v in (None, str(x.get('truth_number'))) for v in vals)
        truth = x.get('truth_number')
        explicit_positive = x.get('case_type') == 'correct_name' or cid == 'ed_5245_chloe_22'
        negative = not explicit_positive and (
            x.get('case_type') == 'wrong_name_regression' or x.get('truth_not_number') not in (None, '')
            or x.get('case_type') in ('frame_invariant', 'split_regression'))
        missed = False
        if truth is not None and not negative:
            first = vals[0] if vals else None
            missed = unnamed_label(first, tid)
            if missed:
                ok = False
        results.append(dict(id=cid, passed=bool(ok), vals=dict(c), truth=truth,
                            **({'miss': 'unnamed'} if missed else {})))
    return results

def coverage_cases(drawn):
    out = []
    for x in GT['identity']:
        if x.get('case_type') != 'coverage':
            continue
        fi = (x.get('frames') or [None])[0]
        lab = drawn_label(drawn, fi, x['track_id']) if fi is not None else None
        out.append(dict(id=x['id'], track=x['track_id'], frame=fi, truth=x.get('truth_number'), drawn=lab,
                        named_correct=lab == str(x.get('truth_number'))))
    return out

if __name__ == '__main__':
    local = pickle.load(open('v6_1k/work/v6_1k_drawn.pkl', 'rb'))['drawn']
    polish = pickle.load(open('v6_5/work/v6_5_drawn.pkl', 'rb'))['drawn']
    report = {}
    for name, drawn in (('local_only', local), ('local_plus_polish', polish)):
        s = score(drawn)
        corr = score_corrections(drawn)
        cov = coverage_cases(drawn)
        report[name] = {
            'precision': s['precision'], 'precision_num': s['precision_num'], 'precision_den': s['precision_den'], 'precision_ci95': s['precision_ci95'],
            'coverage': s['coverage'], 'coverage_num': s['coverage_num'], 'coverage_den': s['coverage_den'], 'coverage_ci95': s['coverage_ci95'],
            'mixed_named': s['mixed_named'], 'mixed_n': s['mixed_n'],
            'wrong': s['wrong'],
            'corrections_passed': sum(r['passed'] for r in corr), 'corrections_n': len(corr),
            'corrections': corr,
            'coverage_cases': cov,
        }
        print(name, 'P', s['precision'], f"{s['precision_num']}/{s['precision_den']}", s['precision_ci95'],
              'C', s['coverage'], f"{s['coverage_num']}/{s['coverage_den']}", s['coverage_ci95'],
              'mixed', s['mixed_named'], '/', s['mixed_n'],
              'corr', sum(r['passed'] for r in corr), '/', len(corr))
        print('  wrong', s['wrong'])
        print('  corr fails', [r for r in corr if not r['passed']])
        print('  coverage cases', cov)
    wg.dump_json(report, wg.out_path('name_scores.json'), indent=1)
