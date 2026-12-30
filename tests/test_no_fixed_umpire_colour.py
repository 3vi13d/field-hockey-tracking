"""Guard: no stage of the active pipeline may decide an umpire by a fixed colour such as yellow.

The active pipeline is the chain (chain/*.py) plus the rules and umpire stage (src/rules_umpire.py)
and every local module they import, directly or indirectly, plus scripts they run by path. A fixed umpire colour is a colour word
(yellow, pink, red, ...) used in code that labels or filters umpires, or a parameter named after a
colour for that purpose (yellow_db, pink_da). Comments and docstrings are ignored.
"""
import ast
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLOURS = ('yellow', 'pink', 'red', 'orange', 'green', 'purple', 'neon')
COLOUR_RE = re.compile(r'(?<![a-z])(' + '|'.join(COLOURS) + r')(?![a-z])', re.I)
UMPIRE_RE = re.compile(r'ump|official|referee', re.I)


def _local_modules():
    mods = {}
    for d in ('chain', 'src'):
        p = os.path.join(ROOT, d)
        if os.path.isdir(p):
            for f in os.listdir(p):
                if f.endswith('.py'):
                    mods.setdefault(f[:-3], os.path.join(p, f))
    return mods


def active_files():
    mods = _local_modules()
    starts = [os.path.join(ROOT, 'src', 'rules_umpire.py')]
    chain = os.path.join(ROOT, 'chain')
    if os.path.isdir(chain):
        starts += [os.path.join(chain, f) for f in os.listdir(chain) if f.endswith('.py')]
    else:
        starts += [os.path.join(ROOT, 'src', 'run_name_drop_kit.py')]
    for name in ('clean_kit_bands.py', 'extract_clean_bands.py', 'prepare_name_drop_kit.py'):
        for d in ('chain', 'src'):
            q = os.path.join(ROOT, d, name)
            if os.path.isfile(q):
                starts.append(q)
    seen, todo = set(), [s for s in starts if os.path.exists(s)]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        tree = ast.parse(open(path).read())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split('.')[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split('.')[0]]
            for n in names:
                if n in mods:
                    todo.append(mods[n])
            # Scripts the chain runs by path (runpy / execute), including copies outside this folder.
            joined = None
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'join':
                parts = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                if parts and parts[-1].endswith('.py'):
                    joined = '/'.join(parts)
            if joined or (isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith('.py')):
                cand = joined or node.value
                paths = [cand] if os.path.isabs(cand) else [
                    os.path.join(os.path.dirname(path), cand),
                    os.path.join(ROOT, cand),
                ]
                for q in paths:
                    if os.path.isfile(q):
                        todo.append(os.path.abspath(q))
                # Relative script paths are resolved against each game's analysis root.
                if not os.path.isabs(cand):
                    for base in _analysis_roots():
                        q = os.path.join(base, cand)
                        if os.path.isfile(q):
                            todo.append(os.path.abspath(q))
    # Both copies of the kit classifier are part of the active pipeline when either is imported.
    for d in ('chain', 'src'):
        q = os.path.join(ROOT, d, 'adaptive_kit_v3.py')
        if os.path.isfile(q) and any(os.path.basename(f) == 'adaptive_kit_v3.py' for f in seen):
            seen.add(os.path.abspath(q))
    return sorted(seen)


def _analysis_roots():
    roots = []
    parent = os.path.dirname(ROOT)
    leon = os.path.join(os.path.dirname(parent), '_leon_lhoe150')
    if os.path.isdir(leon):
        roots.append(leon)
    if os.path.isdir(parent):
        roots.append(parent)
        for name in os.listdir(parent):
            q = os.path.join(parent, name)
            if os.path.isdir(q) and name.endswith('_analysis'):
                roots.append(q)
    return roots


def fixed_umpire_colours(path):
    src = open(path).read()
    tree = ast.parse(src)
    hits = []
    for node in ast.walk(tree):
        text = None
        if isinstance(node, ast.Name):
            text = node.id
        elif isinstance(node, ast.arg):
            text = node.arg
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
        elif isinstance(node, ast.Attribute):
            text = node.attr
        if not text or not COLOUR_RE.search(text):
            continue
        # Look at the enclosing statement's source for an umpire decision.
        line = src.splitlines()[node.lineno - 1]
        if UMPIRE_RE.search(line) or re.search(r'yellow_db|pink_da|official_sat|ump_', text, re.I):
            hits.append((node.lineno, line.strip()))
    # Colour-named umpire parameters declared on their own line.
    for i, line in enumerate(src.splitlines(), 1):
        if re.search(r'add_argument[(]--(yellow|pink|red)_', line) and (i, line.strip()) not in hits:
            hits.append((i, line.strip()))
    return hits


class NoFixedUmpireColour(unittest.TestCase):
    def test_active_pipeline_has_no_fixed_umpire_colour(self):
        files = active_files()
        self.assertTrue(any(f.endswith('umpire_kit.py') for f in files), files)
        bad = {os.path.relpath(f, ROOT): h for f in files for h in [fixed_umpire_colours(f)] if h}
        self.assertEqual(bad, {}, 'fixed umpire colour in the active pipeline: %r' % bad)

    def test_guard_catches_a_yellow_umpire_rule(self):
        import tempfile
        with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as fh:
            fh.write("yellow = b > 12\numpire = yellow\n")
            name = fh.name
        try:
            self.assertTrue(fixed_umpire_colours(name))
        finally:
            os.unlink(name)


if __name__ == '__main__':
    unittest.main()
