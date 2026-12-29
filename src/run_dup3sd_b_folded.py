"""Run dup3sd_b in the v6.19c process.

The v6.19c drawn output stays in memory. Boxes, tracks, reads, bands and the
cluster model are loaded once and reused by the duplicate-box, single-digit and
keeper steps. Intermediate pickles are round-tripped in memory with the same
protocol the separate scripts write, so the final bytes match the promoted output.

Usage: run_dup3sd_b_folded.py ROOT GAME LOOKUP DRAWN_IN
Environment: FHT_RUN_DIR is the repeat folder.
"""
import os, sys, io, json, pickle, runpy, builtins
import numpy as np

ROOT = os.path.abspath(sys.argv[1])
G = sys.argv[2]
RUN = os.environ['FHT_RUN_DIR']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dup3sd_b_config as dcfg
CFG = dcfg.load_config()
SCR = dcfg.runner_path(CFG, 'scripts', '.')
C19C = dcfg.runner_path(CFG, 'v6_19c')

sys.path.insert(0, ROOT)
import safe_output as wg

held = {}
_dump = wg.dump_pickle

def dump_pickle(obj, path, overwrite=None, protocol=pickle.DEFAULT_PROTOCOL):
    if os.path.basename(str(path)) == f'{G}_v6_19c_drawn.pkl':
        held['v619c'] = obj
        held['v619c_protocol'] = protocol
    return _dump(obj, path, overwrite=overwrite, protocol=protocol)
wg.dump_pickle = dump_pickle

saved_argv = sys.argv[:]
sys.argv = saved_argv[:]
runpy.run_path(C19C, run_name='__main__')
sys.argv = saved_argv

base_obj = held['v619c']
buf = io.BytesIO()
pickle.dump(base_obj, buf, protocol=held['v619c_protocol'])
base_obj = pickle.loads(buf.getvalue())

cache = {}
_open = builtins.open
_json_load = json.load
_pickle_load = pickle.load
_np_load = np.load

def cached_json_load(fp, *a, **k):
    name = getattr(fp, 'name', None)
    if name and os.path.exists(name) and name not in cache:
        cache[name] = _json_load(fp, *a, **k)
        return cache[name]
    if name in cache:
        return cache[name]
    return _json_load(fp, *a, **k)

def cached_pickle_load(fp, *a, **k):
    name = getattr(fp, 'name', None)
    if isinstance(fp, io.BytesIO):
        return _pickle_load(fp, *a, **k)
    if name and name not in cache:
        cache[name] = _pickle_load(fp, *a, **k)
        return cache[name]
    if name in cache:
        return cache[name]
    return _pickle_load(fp, *a, **k)

def cached_np_load(path, *a, **k):
    key = ('np', os.fspath(path) if not hasattr(path, 'read') else None)
    if key[1] is None:
        return _np_load(path, *a, **k)
    if key not in cache:
        cache[key] = _np_load(path, *a, **k)
    return cache[key]

json.load = cached_json_load
pickle.load = cached_pickle_load
np.load = cached_np_load

class Mem:
    def __init__(self, obj=None, data=None):
        self.obj = obj
        self.buf = io.BytesIO(data) if data is not None else io.BytesIO()
        self.name = None
    def write(self, b):
        return self.buf.write(b)
    def read(self, *a):
        return self.buf.read(*a)
    def close(self):
        pass
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False

files = {}
base_path = os.path.join(RUN, f'{G}_v6_19c_drawn.pkl')
dup_path = os.path.join(RUN, f'dup3_{G}.pkl')
mid_path = os.path.join(RUN, f'dup3sd_b_mid_{G}.pkl')
out_path = os.path.join(RUN, f'dup3sd_b_{G}.pkl')
files[os.path.abspath(base_path)] = ('obj', base_obj)

written = {}

def fake_open(path, mode='r', *a, **k):
    ap = os.path.abspath(os.fspath(path)) if not hasattr(path, 'read') else None
    if ap in files and 'r' in mode:
        kind, val = files[ap]
        if kind == 'obj':
            b = io.BytesIO()
            pickle.dump(val, b, protocol=4)
            b.seek(0)
            b.name = ap
            return b
        bio = io.BytesIO(val)
        bio.name = ap
        return bio
    if ap in (os.path.abspath(dup_path), os.path.abspath(mid_path), os.path.abspath(out_path)) and ('w' in mode or 'x' in mode):
        m = Mem()
        m.name = ap
        written[ap] = m
        return m
    return _open(path, mode, *a, **k)

builtins.open = fake_open

def run_script(path, argv):
    sys.argv = argv
    runpy.run_path(path, run_name='__main__')

run_script(os.path.join(SCR, 'dup3sd_b.py'), ['dup3sd_b.py', ROOT, G, dup_path, base_path])
files[os.path.abspath(dup_path)] = ('bytes', written[os.path.abspath(dup_path)].buf.getvalue())

run_script(os.path.join(SCR, 'apply_dup3sd_b.py'), ['apply_dup3sd_b.py', ROOT, G, dup_path, mid_path, base_path])
files[os.path.abspath(mid_path)] = ('bytes', written[os.path.abspath(mid_path)].buf.getvalue())

# keeper clear, same logic as the timing wrapper, writing protocol 4 bytes
CARRY = {'carry_forward', 'carry_backward', 'carry_edge', 'dup_box', 'pan_compensated_rejoin', 'single_digit_weighted'}
KEEPER = dcfg.keeper_ids(CFG, G)

def lab(v):
    return None if v is None else str(v[0] if isinstance(v, tuple) else v)
def src(v):
    return v[1] if isinstance(v, tuple) and len(v) > 1 else None

d = pickle.loads(files[os.path.abspath(mid_path)][1])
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
with _open(out_path, 'wb') as f:
    pickle.dump(d, f, protocol=4)
print('folded', G, 'cleared', len(removed))
