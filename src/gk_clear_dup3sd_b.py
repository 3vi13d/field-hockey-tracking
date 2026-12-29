"""Drop carried player names on keeper tracks listed for this game in the dup3sd_b config.
Usage: gk_clear_dup3sd_b.py ROOT GAME IN_PKL [--run-dir DIR]"""
import os, sys, pickle
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safe_output as wg
import dup3sd_b_config as dcfg
run = wg.begin_run(sys.argv[1], 'dup3sd_b')
ROOT, G, INP = sys.argv[1:4]
KEEPER = dcfg.keeper_ids(dcfg.load_config(), G)

d = pickle.load(open(INP, 'rb'))
d['drawn'], removed = dcfg.clear_keeper_carries(d['drawn'], KEEPER)
d['gk_carry_cleared'] = removed
out = wg.out_path(f'dup3sd_b_{G}.pkl')
wg.dump_pickle(d, out)
print('run', run)
print(G, 'cleared', len(removed), Counter((t, n, s) for f, t, n, s in removed))
if removed:
    print(' span', min(f for f,_,_,_ in removed), max(f for f,_,_,_ in removed))
