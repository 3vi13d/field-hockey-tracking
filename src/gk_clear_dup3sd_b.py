"""Drop carried player names on GK-class boxes. Keeper track ids come from the dup3sd_b config."""
import os, sys, pickle
from collections import Counter
ROOT, G, INP = sys.argv[1:4]
sys.path.insert(0, ROOT)
import safe_output as wg
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dup3sd_b_config as dcfg
run = wg.new_run_dir(ROOT, 'dup3sd_b')
wg.set_run_dir(run)

def lab(v):
    return None if v is None else str(v[0] if isinstance(v, tuple) else v)
def src(v):
    return v[1] if isinstance(v, tuple) and len(v) > 1 else None

CARRY = {'carry_forward', 'carry_backward', 'carry_edge', 'dup_box', 'pan_compensated_rejoin', 'single_digit_weighted'}
KEEPER = dcfg.keeper_ids(dcfg.load_config(), G)

d = pickle.load(open(INP, 'rb'))
drawn = dict(d['drawn'])
removed = []
for key, v in list(drawn.items()):
    fi, tid = key
    if tid not in KEEPER or lab(v) is None:
        continue
    if src(v) in CARRY:
        removed.append((fi, tid, lab(v), src(v)))
        drawn[key] = None
d['drawn'] = drawn
d['gk_carry_cleared'] = removed
out = wg.out_path(f'dup3sd_b_{G}.pkl')
wg.dump_pickle(d, out)
print('run', run)
print(G, 'cleared', len(removed), Counter((t, n, s) for f, t, n, s in removed))
if removed:
    print(' span', min(f for f,_,_,_ in removed), max(f for f,_,_,_ in removed))
