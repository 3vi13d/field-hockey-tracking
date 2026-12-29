"""Run the promoted chain with only the v6.8 name-drop decision replaced.
Usage: run_name_drop_kit.py ROOT GAME CONFIG --run-dir DIR"""
import json, os, pickle, runpy, sys, time
from contextlib import contextmanager


@contextmanager
def preserve_kit_splits(wg):
    """Prevent later stages from restoring names removed by a kit split."""
    blocked = {}
    initial_dump = wg.dump_pickle
    initial_pickle = pickle.dump

    def filtered(obj):
        if not blocked or not isinstance(obj, dict):
            return obj
        changed = {}
        for field in ("drawn", "display"):
            values = obj.get(field)
            if not isinstance(values, dict):
                continue
            out = None
            for key, digit in blocked.items():
                value = values.get(key)
                if value is not None:
                    label = str(value[0] if isinstance(value, (tuple, list)) else value)
                    if label == digit:
                        if out is None:
                            out = dict(values)
                        out[key] = None
            if out is not None:
                changed[field] = out
        return dict(obj, **changed) if changed else obj

    def dump(obj, path, overwrite=None, protocol=pickle.DEFAULT_PROTOCOL):
        if os.path.basename(str(path)) == "v6_8_drawn.pkl" and isinstance(obj, dict) and "kit_split_blocked" in obj:
            obj = dict(obj)
            for fi, tid, digit in obj.pop("kit_split_blocked"):
                blocked[(fi, tid)] = digit
        else:
            new = filtered(obj)
            # The folded runner reuses the object it writes.
            if new is not obj:
                obj.update(new)
        return initial_dump(obj, path, overwrite=overwrite, protocol=protocol)

    def pickle_dump(obj, file, protocol=None, **kwargs):
        return initial_pickle(filtered(obj), file, protocol, **kwargs)

    wg.dump_pickle = dump
    pickle.dump = pickle_dump
    try:
        yield
    finally:
        wg.dump_pickle = initial_dump
        pickle.dump = initial_pickle


def execute(path, argv=None):
    sys.argv = [str(path)] + [str(x) for x in (argv or [])]
    runpy.run_path(str(path), run_name="__main__")

def main():
    root = os.path.abspath(sys.argv[1])
    game, cfg = sys.argv[2], os.path.abspath(sys.argv[3])
    os.chdir(root)
    sys.path.insert(0, root)
    import safe_output as wg
    if len(sys.argv) > 5 and sys.argv[4] == "--run-dir":
        wg.set_run_dir(sys.argv[5])
    elif not os.environ.get("FHT_RUN_DIR"):
        wg.set_run_dir(wg.new_run_dir(root, "name_drop_kit"))
    if os.environ.get("FHT_RUN_DIR"):
        wg.set_run_dir(os.environ["FHT_RUN_DIR"])
    run = wg.run_dir()
    os.environ["FHT_NAME_KIT_CONFIG"] = cfg
    with open(cfg) as f:
        config = json.load(f)
    pipe = config["pipeline"]
    p = lambda x: x if os.path.isabs(x) else os.path.join(root, x)
    here = os.path.dirname(os.path.abspath(__file__))
    base = p(pipe["kit_gate_data"])

    t0 = time.perf_counter()
    execute(p(pipe.get("build_v6_1k", "v6_1k/build_v6_1k.py")))
    with preserve_kit_splits(wg):
        execute(os.path.join(here, "clean_single_digit_name_kit.py"))
        carry = p("v6_9/carry_over.py")
        with open(carry) as f:
            source = f.read()
        old = "pickle.load(open('v6_9/work/piece_cache.pkl', 'rb'))"
        if source.count(old) != 1:
            raise ValueError("unexpected carry-over source")
        source = source.replace(old, "pickle.load(open(" + repr(p(config["piece_cache"])) + ", 'rb'))")
        sys.argv = [carry]
        exec(compile(source, carry, "exec"), {"__name__": "__main__", "__file__": carry})
        execute(p("v6_14_camera_pan/camera_pan.py"))
        gate_out = os.path.join(run, game + "_v6_16d_drawn.pkl")
        execute(p(pipe["kit_gate"]), [
            os.path.join(base, game + "_bands.npz"), os.path.join(base, game + "_cluster_model.json"),
            os.path.join(run, "v6_14_drawn.pkl"), game + "_v6_16d_drawn.pkl", game + "_gate_d.json",
            "--run-dir", run])
        execute(p(pipe.get("folded_runner", os.path.join(here, "run_dup3sd_b_folded.py"))),
                [root, game, p(pipe["lost_name_lookup"]), gate_out])
    print("WALL", time.perf_counter() - t0)
    print("RUN", run)

if __name__ == "__main__":
    main()
