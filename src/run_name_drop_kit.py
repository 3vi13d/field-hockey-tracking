"""Run the promoted chain with only the v6.8 name-drop decision replaced.
Usage: run_name_drop_kit.py ROOT GAME CONFIG [--run-dir DIR]

CONFIG is a per-game JSON file; see configs/name_drop_kit.example.json. The carry-over,
camera-pan and piece-cache stages are local scripts under ROOT, named in CONFIG["pipeline"]."""
import gc, json, os, pickle, runpy, sys, time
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


CACHE_STATE = {"digit_reads": None, "rebuild_piece": False}


def _sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_build_version(code_dir, root):
    """Version of the code that builds the digit-read cache."""
    import hashlib
    h = hashlib.sha256()
    local = os.path.join(code_dir, "v6_9", "build_cache.py")
    builder = local if os.path.isfile(local) else os.path.join(root, "v6_9", "build_cache.py")
    h.update(b"build_cache\0")
    h.update(_sha256_file(builder).encode())
    confusion = os.path.join(code_dir, "src", "ocr_confusion.py")
    if os.path.isfile(confusion):
        h.update(b"ocr_confusion\0")
        h.update(_sha256_file(confusion).encode())
    piece = os.path.join(root, "v6_9", "build_piece_cache.py")
    h.update(b"build_piece_cache\0")
    h.update(_sha256_file(piece).encode())
    return h.hexdigest(), builder


def baseline_cache_version(root):
    import hashlib
    h = hashlib.sha256()
    h.update(b"build_cache\0")
    h.update(_sha256_file(os.path.join(root, "v6_9", "build_cache.py")).encode())
    h.update(b"build_piece_cache\0")
    h.update(_sha256_file(os.path.join(root, "v6_9", "build_piece_cache.py")).encode())
    return h.hexdigest()


def install_digit_reads_redirect(rebuilt):
    """Make later stages read the digit cache rebuilt by this run."""
    import builtins
    real_open = builtins.open
    target = os.path.realpath(rebuilt)

    def redirected(file, *args, **kwargs):
        try:
            name = os.fspath(file)
        except TypeError:
            return real_open(file, *args, **kwargs)
        if isinstance(name, str) and name.endswith("digit_reads.pkl") and os.path.realpath(name) != target:
            mode = args[0] if args else kwargs.get("mode", "r")
            if "r" in str(mode) and "w" not in str(mode) and "a" not in str(mode):
                return real_open(target, *args, **kwargs)
        return real_open(file, *args, **kwargs)

    builtins.open = redirected


def refresh_digit_cache(wg, root, run, code_dir):
    """Rebuild digit reads when the cache-build code version differs from the saved cache."""
    version, builder = cache_build_version(code_dir, root)
    if version == baseline_cache_version(root):
        CACHE_STATE["digit_reads"] = None
        CACHE_STATE["rebuild_piece"] = False
        return
    saved_argv = sys.argv[:]
    try:
        execute(builder)
    finally:
        sys.argv = saved_argv
    rebuilt = os.path.join(run, "digit_reads.pkl")
    if not os.path.isfile(rebuilt):
        raise FileNotFoundError("digit cache rebuild did not write " + rebuilt)
    CACHE_STATE["digit_reads"] = rebuilt
    CACHE_STATE["rebuild_piece"] = True
    install_digit_reads_redirect(rebuilt)
    with open(os.path.join(run, "digit_reads_version.txt"), "w") as f:
        f.write(version + chr(10))



def _read_counts(reads, tid, frames):
    from collections import Counter
    full = Counter()
    part = Counter()
    for fi in frames:
        for txt, cf in reads.get((tid, fi), ()):
            if cf < 0.6:
                continue
            if len(txt) == 2:
                full[txt] += 1
            elif len(txt) == 1:
                part[txt] += 1
    return full, part


def update_piece_cache_from_reads(wg, root, run):
    """Update the saved piece cache for digit reads that changed, without rescanning every piece."""
    from collections import Counter
    saved_piece = os.path.join(root, "v6_9", "work", "piece_cache.pkl")
    saved_reads_path = os.path.join(root, "v6_9", "work", "digit_reads.pkl")
    new_reads_path = CACHE_STATE["digit_reads"]
    with open(saved_piece, "rb") as f:
        cache = list(pickle.load(f))
    with open(saved_reads_path, "rb") as f:
        old_reads = pickle.load(f)
    with open(new_reads_path, "rb") as f:
        new_reads = pickle.load(f)
    with open(os.path.join(run, "v6_8_drawn.pkl"), "rb") as f:
        pieces = pickle.load(f)["pieces"]
    changed = set()
    for key in set(old_reads) | set(new_reads):
        if old_reads.get(key) != new_reads.get(key):
            changed.add(key)
    if len(cache) != len(pieces):
        saved_argv = sys.argv[:]
        try:
            execute(os.path.join(root, "v6_9", "build_piece_cache.py"))
        finally:
            sys.argv = saved_argv
        return os.path.join(run, "piece_cache.pkl")
    for i, piece in enumerate(pieces):
        tid = piece["tid"]
        frames = piece["frames"]
        touched = [fi for fi in frames if (tid, fi) in changed]
        if not touched:
            continue
        full = Counter(cache[i].get("full") or {})
        part = Counter(cache[i].get("part") or {})
        for fi in touched:
            for txt, cf in old_reads.get((tid, fi), ()):
                if cf < 0.6:
                    continue
                if len(txt) == 2:
                    full[txt] -= 1
                elif len(txt) == 1:
                    part[txt] -= 1
            for txt, cf in new_reads.get((tid, fi), ()):
                if cf < 0.6:
                    continue
                if len(txt) == 2:
                    full[txt] += 1
                elif len(txt) == 1:
                    part[txt] += 1
        cache[i] = dict(
            cache[i],
            full={k: v for k, v in full.items() if v},
            part={k: v for k, v in part.items() if v},
        )
    out = os.path.join(run, "piece_cache.pkl")
    wg.dump_pickle(cache, out, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def refresh_carry_cache(wg, root, run, builder=None):
    """Reuse the saved carry cache and recompute pieces handled by the name-drop stage."""
    from collections import Counter

    builder = builder or os.path.join(root, "v6_9", "build_piece_cache.py")
    saved = os.path.join(root, "v6_9", "work", "piece_cache.pkl")
    if CACHE_STATE["rebuild_piece"]:
        saved = update_piece_cache_from_reads(wg, root, run)
    if not os.path.exists(saved):
        execute(builder)
        return
    with open(saved, "rb") as f:
        cache = pickle.load(f)
    with open(os.path.join(run, "v6_8_drawn.pkl"), "rb") as f:
        D = pickle.load(f)
    if len(cache) != len(D["pieces"]):
        execute(builder)
        return
    with open(os.path.join(root, "v6_8", "work", "signal_cache.pkl"), "rb") as f:
        relevant = pickle.load(f)
    cache = list(cache)
    drawn = D["drawn"]
    for key in relevant:
        i = int(key)
        piece = D["pieces"][i]
        counts = Counter()
        for fi in piece["frames"]:
            value = drawn.get((fi, piece["tid"]))
            if value is not None:
                label = str(value[0] if isinstance(value, tuple) else value)
                if label:
                    counts[label] += 1
        name = max(counts, key=counts.get) if counts else None
        if name != cache[i]["name"]:
            cache[i] = dict(cache[i], name=name)
    out_name = "piece_cache_refreshed.pkl" if CACHE_STATE["rebuild_piece"] else "piece_cache.pkl"
    wg.dump_pickle(cache, os.path.join(run, out_name), protocol=pickle.HIGHEST_PROTOCOL)
    if CACHE_STATE["rebuild_piece"]:
        CACHE_STATE["piece_cache"] = os.path.join(run, out_name)


@contextmanager
def inline_kit_data(wg, root, run, config):
    """Build the kit lookup inside the chain and share its inputs with later stages."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import builtins
    import io
    import numpy as np
    import prepare_name_drop_kit as prep

    inline = "team_lookup" not in config
    if not inline:
        yield config
        return

    resolve = lambda x: os.path.abspath(x if os.path.isabs(x) else os.path.join(root, x))
    bands_path = resolve(config["bands"])
    model_path = resolve(config["cluster_model"])
    old_dump = wg.dump_pickle
    old_load = pickle.load
    old_np = np.load
    old_open = builtins.open
    memory = {}
    inputs = {}

    class Bands(dict):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def close(self):
            pass

    def dump(obj, path, overwrite=None, protocol=pickle.DEFAULT_PROTOCOL):
        result = old_dump(obj, path, overwrite=overwrite, protocol=protocol)
        if os.path.basename(str(path)) == "piece_cache.pkl":
            memory[os.path.abspath(path)] = obj
        return result

    def load(file, *args, **kwargs):
        name = getattr(file, "name", None)
        if isinstance(name, (str, os.PathLike)):
            key = os.path.abspath(name)
            if key in memory:
                file.close()
                return memory[key]
        return old_load(file, *args, **kwargs)

    def np_load(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and os.path.abspath(path) == bands_path and not args and not kwargs:
            if "rows" not in inputs:
                with old_np(path) as z:
                    inputs["rows"] = z["rows"]
                    if "overlap" in z.files:
                        inputs["overlap"] = z["overlap"]
            bands = Bands(rows=inputs["rows"])
            if "overlap" in inputs:
                bands["overlap"] = inputs["overlap"]
            return bands
        return old_np(path, *args, **kwargs)

    def open_shared(path, mode="r", *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and mode in ("r", "rt") and os.path.abspath(path) == model_path:
            if "model_text" not in inputs:
                with old_open(path, "r") as f:
                    inputs["model_text"] = f.read()
            f = io.StringIO(inputs["model_text"])
            return f
        return old_open(path, mode, *args, **kwargs)

    runtime = dict(config)
    runtime["team_lookup"] = os.path.join(run, "team_lookup_inline.pkl")
    runtime["piece_cache"] = CACHE_STATE.get("piece_cache") or os.path.join(run, "piece_cache.pkl")
    original_config = os.environ.get("FHT_NAME_KIT_CONFIG")

    # Save only the small configuration; the lookup itself stays in memory.
    cfg_path = os.path.join(run, "name_drop_runtime_config.json")
    wg.dump_json(runtime, cfg_path)
    os.environ["FHT_NAME_KIT_CONFIG"] = cfg_path

    state = {"built": False}

    def load_and_capture(obj, path, overwrite=None, protocol=pickle.DEFAULT_PROTOCOL):
        result = dump(obj, path, overwrite=overwrite, protocol=protocol)
        if os.path.basename(str(path)) == "v6_1k_drawn.pkl":
            with np_load(bands_path) as z:
                rows = z["rows"]
                overlap = z.get("overlap")
            with open_shared(model_path) as f:
                model = json.load(f)
            model = inputs.setdefault("model", model)
            with old_open(os.path.join(root, "v6_8", "work", "signal_cache.pkl"), "rb") as f:
                signal = old_load(f)
            relevant = {int(k) for k in signal}
            pieces = prep.build_team_lookup(obj, rows, model, config, relevant, overlap)
            path_lookup = runtime["team_lookup"]
            prep.SHARED.update(lookup_path=os.path.abspath(path_lookup),
                               lookup=dict(pieces=pieces, appearance_model=model))
            state["built"] = True
        return result

    wg.dump_pickle = load_and_capture
    pickle.load = load
    np.load = np_load
    builtins.open = open_shared
    try:
        yield runtime
    finally:
        wg.dump_pickle = old_dump
        pickle.load = old_load
        np.load = old_np
        builtins.open = old_open
        prep.SHARED.clear()
        if original_config is None:
            os.environ.pop("FHT_NAME_KIT_CONFIG", None)
        else:
            os.environ["FHT_NAME_KIT_CONFIG"] = original_config


def execute(path, argv=None):
    sys.argv = [str(path)] + [str(x) for x in (argv or [])]
    runpy.run_path(str(path), run_name="__main__")

def select_folded_runner(here, pipe, p):
    """Use the single-digit stage shipped with this code, not a stale config snapshot."""
    if os.path.basename(here) == "chain":
        local = os.path.normpath(os.path.join(here, "..", "src", "run_dup3sd_b_folded.py"))
    else:
        local = os.path.join(here, "run_dup3sd_b_folded.py")
    if os.path.isfile(local):
        return local
    return p(pipe.get("folded_runner", os.path.join(here, "run_dup3sd_b_folded.py")))


def main():
    root = os.path.abspath(sys.argv[1])
    game, cfg = sys.argv[2], os.path.abspath(sys.argv[3])
    os.chdir(root)
    sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), root]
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
    code_dir = os.path.dirname(here)
    if os.path.basename(here) == "chain":
        code_dir = os.path.dirname(here)
    else:
        code_dir = os.path.dirname(here)
    refresh_digit_cache(wg, root, run, code_dir)
    with inline_kit_data(wg, root, run, config) as runtime:
        execute(p(pipe.get("build_v6_1k", os.path.join(here, "build_v6_1k.py"))))
        with preserve_kit_splits(wg):
            execute(os.path.join(here, "clean_single_digit_name_kit.py"))
            if "team_lookup" not in config:
                refresh_carry_cache(wg, root, run, p(pipe.get("build_piece_cache", "v6_9/build_piece_cache.py")))
            if CACHE_STATE.get("piece_cache"):
                runtime["piece_cache"] = CACHE_STATE["piece_cache"]
            carry = p(pipe.get("carry_over", "v6_9/carry_over.py"))
            with open(carry) as f:
                source = f.read()
            old = "pickle.load(open('v6_9/work/piece_cache.pkl', 'rb'))"
            if source.count(old) != 1:
                raise ValueError("unexpected carry-over source")
            source = source.replace(old, "pickle.load(open(" + repr(p(runtime["piece_cache"])) + ", 'rb'))")
            sys.argv = [carry]
            exec(compile(source, carry, "exec"), {"__name__": "__main__", "__file__": carry})
            execute(p(pipe.get("camera_pan", "v6_14_camera_pan/camera_pan.py")))
            gate_out = os.path.join(run, game + "_v6_16d_drawn.pkl")
            execute(p(pipe.get("kit_gate", os.path.join(here, "lookup_gate.py"))), [
                os.path.join(base, game + "_bands.npz"), os.path.join(base, game + "_cluster_model.json"),
                os.path.join(run, "v6_14_drawn.pkl"), game + "_v6_16d_drawn.pkl", game + "_gate_d.json",
                "--run-dir", run])
            execute(select_folded_runner(here, pipe, p),
                    [root, game, p(pipe["lost_name_lookup"]), gate_out])
    print("WALL", time.perf_counter() - t0)
    print("RUN", run)

if __name__ == "__main__":
    # The track graph is large; cyclic GC only rescans it during this short chain.
    gc_on = gc.isenabled()
    gc.disable()
    try:
        main()
    finally:
        if gc_on:
            gc.enable()
