
import builtins, runpy, sys, time
from pathlib import Path

original_import = builtins.__import__
original_run = runpy.run_path
installed = False

def timed_run(path, *args, **kwargs):
    name = Path(str(path)).name
    if name in ("run_dup3sd_b_folded.py", "apply_dup3sd_b.py"):
        t = time.perf_counter()
        try:
            return original_run(path, *args, **kwargs)
        finally:
            tag = "FOLDED_TIME" if name == "run_dup3sd_b_folded.py" else "SINGLE_DIGIT_TIME"
            print(tag, time.perf_counter() - t, flush=True)
    return original_run(path, *args, **kwargs)

def timed_conserve_import(name, *args, **kwargs):
    global installed
    module = original_import(name, *args, **kwargs)
    if name == "rules_umpire" and not installed and hasattr(module, "conserve"):
        original = module.conserve
        def conserve(*a, **k):
            t = time.perf_counter()
            try:
                return original(*a, **k)
            finally:
                print("NC_TIME", time.perf_counter() - t, flush=True)
        module.conserve = conserve
        installed = True
    return module

builtins.__import__ = timed_conserve_import
runpy.run_path = timed_run
chain = str(Path.home() / "fieldhockey/AI/_leon_ball4/chain4b.py")
sys.argv = [chain] + sys.argv[1:]
original_run(chain, run_name="__main__")
