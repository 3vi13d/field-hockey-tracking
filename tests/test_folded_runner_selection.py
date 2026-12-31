import ast
import os
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class FoldedRunnerSelectionTests(unittest.TestCase):
    def assert_selects_current_bundle(self, layout, configured):
        path = os.path.join(ROOT, "src", "run_name_drop_kit.py")
        with open(path) as f:
            tree = ast.parse(f.read())
        calls = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "execute" and "folded" in ast.unparse(n)]
        self.assertEqual(len(calls), 1)
        helpers = [n for n in tree.body
                   if isinstance(n, ast.FunctionDef) and n.name == "select_folded_runner"]
        with tempfile.TemporaryDirectory() as tmp:
            here = os.path.join(tmp, layout)
            os.makedirs(here, exist_ok=True)
            os.makedirs(os.path.join(tmp, "src"), exist_ok=True)
            local = os.path.join(tmp, "src", "run_dup3sd_b_folded.py")
            open(local, "w").close()
            if layout == "chain":
                open(os.path.join(here, "run_dup3sd_b_folded.py"), "w").close()
            pipe = {}
            if configured:
                pipe["folded_runner"] = os.path.join(tmp, "old", "run_dup3sd_b_folded.py")
            got = []
            p = lambda x: os.path.normpath(x)
            env = dict(os=os, here=here, pipe=pipe, p=p, root=tmp, game="game_b",
                       gate_out="gate", execute=lambda path, argv=None: got.append(path))
            pipe["lost_name_lookup"] = "lookup"
            mod = ast.Module(body=helpers + [ast.Expr(value=calls[0])], type_ignores=[])
            exec(compile(ast.fix_missing_locations(mod), path, "exec"), env)
            self.assertEqual(got, [local])

    def test_chain_ignores_stale_folded_runner(self):
        self.assert_selects_current_bundle("chain", True)

    def test_src_ignores_stale_folded_runner(self):
        self.assert_selects_current_bundle("src", True)

    def test_chain_without_configured_runner(self):
        self.assert_selects_current_bundle("chain", False)


if __name__ == "__main__":
    unittest.main()
