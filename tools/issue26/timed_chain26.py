import builtins, runpy, sys, time
from pathlib import Path

original_import = builtins.__import__
installed = False

def timed_conserve_import(name, *args, **kwargs):
    global installed
    module = original_import(name, *args, **kwargs)
    if not installed and name == "rules_umpire":
        nc = sys.modules.get("name_conservation")
        if nc is not None:
            original = nc.conserve
            def conserve(*a, **k):
                t = time.perf_counter()
                try:
                    return original(*a, **k)
                finally:
                    print("NC_TIME", time.perf_counter() - t, flush=True)
            nc.conserve = conserve
            installed = True
    return module

builtins.__import__ = timed_conserve_import
chain = str(Path.home() / "fieldhockey/AI/_leon_ball4/chain4b.py")
sys.argv = [chain] + sys.argv[1:]
runpy.run_path(chain, run_name="__main__")
