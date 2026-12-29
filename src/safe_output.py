"""Write guard: a run never overwrites an earlier output.

Every pipeline, scoring or speed run writes into its own new folder <stage>_YYYYMMDD_HHMMSS
(begin_run). Writes go through guarded_open / dump_pickle / dump_json / save_npy, which
- refuse a target outside the current run folder (earlier version folders stay read-only),
- refuse a target that already exists, unless overwrite=True; then the old file is first
  copied to <name>.bak_YYYYMMDD_HHMMSS.
Command line: --overwrite turns overwrite on; --run-dir DIR joins an existing run folder.
Environment (for child processes): FHT_RUN_DIR, FHT_OVERWRITE=1.
scorecards.csv is only appended to, after a timestamped backup (append_scorecard_rows).
"""
import csv
import datetime
import io
import json
import os
import pickle
import re
import shutil
import sys

RUN_DIR_RE = re.compile(r"^.+_\d{8}_\d{6}$")
_run_dir = None
_overwrite = False


class OutputGuardError(RuntimeError):
    pass


def _stamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def _free_backup_name(path):
    base = f"{path}.bak_{_stamp()}"
    cand, n = base, 1
    while os.path.exists(cand):
        cand, n = f"{base}_{n}", n + 1
    return cand


def new_run_dir(root, stage, when=None):
    """Create <root>/<stage>_YYYYMMDD_HHMMSS. Fails if it already exists."""
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$", stage):
        raise OutputGuardError(f"bad stage name {stage!r}")
    path = os.path.join(os.path.abspath(root), f"{stage}_{(when or datetime.datetime.now()).strftime('%Y%m%d_%H%M%S')}")
    try:
        os.mkdir(path)
    except FileExistsError:
        raise OutputGuardError(f"run folder already exists, refusing to reuse it: {path}")
    return path


def set_run_dir(path, overwrite=False):
    global _run_dir, _overwrite
    path = os.path.realpath(path)
    probe = path
    while not RUN_DIR_RE.match(os.path.basename(probe)) and os.path.dirname(probe) != probe:
        probe = os.path.dirname(probe)  # a subfolder of a run folder (e.g. one timing repeat) is allowed
    if not RUN_DIR_RE.match(os.path.basename(probe)) or not os.path.isdir(path):
        raise OutputGuardError(f"not an existing <stage>_YYYYMMDD_HHMMSS run folder: {path}")
    _run_dir, _overwrite = path, bool(overwrite)
    os.environ["FHT_RUN_DIR"] = path
    if overwrite:
        os.environ["FHT_OVERWRITE"] = "1"
    else:
        os.environ.pop("FHT_OVERWRITE", None)
    return path


def begin_run(root, stage, argv=None):
    """Start a run: join FHT_RUN_DIR / --run-dir DIR if given, else create a new run folder.
    Removes --overwrite and --run-dir DIR from argv (default sys.argv). Returns the run folder."""
    argv = sys.argv if argv is None else argv
    overwrite = os.environ.get("FHT_OVERWRITE") == "1"
    run_dir = os.environ.get("FHT_RUN_DIR")
    rest = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--overwrite":
            overwrite = True
        elif a == "--run-dir" and i + 1 < len(argv):
            run_dir = argv[i + 1]
            i += 1
        else:
            rest.append(a)
        i += 1
    argv[:] = rest
    return set_run_dir(run_dir or new_run_dir(root, stage), overwrite)


def run_dir():
    if _run_dir is None:
        raise OutputGuardError("no run folder: call begin_run() first")
    return _run_dir


def out_path(name):
    """Path for an output file inside the current run folder (basename of a legacy path is kept)."""
    return os.path.join(run_dir(), os.path.basename(name))


def in_path(legacy):
    """Read path: the same-named output of the current run if it exists, else the earlier file."""
    if _run_dir is not None:
        cand = os.path.join(_run_dir, os.path.basename(legacy))
        if os.path.exists(cand):
            return cand
    return legacy


def check_write(path, overwrite=None):
    """Raise unless path may be written. Returns the backup path made, or None."""
    full = os.path.realpath(path)
    # With no run folder set (command-line tools that name their own --out), only the overwrite check applies.
    if _run_dir is not None and os.path.dirname(full) != _run_dir and not full.startswith(_run_dir + os.sep):
        raise OutputGuardError(f"refusing to write outside the run folder {_run_dir}: {path}")
    if not os.path.lexists(full):
        return None
    if not (_overwrite if overwrite is None else overwrite):
        raise OutputGuardError(f"refusing to overwrite existing output {path} (pass --overwrite to back it up and replace it)")
    bak = _free_backup_name(full)
    shutil.copy2(full, bak)
    return bak


def guarded_open(path, mode="w", overwrite=None, **kw):
    if not any(c in mode for c in "wax+"):
        raise ValueError("guarded_open is for writing; use open() to read")
    check_write(path, overwrite)
    return open(path, mode, **kw)


def dump_pickle(obj, path, overwrite=None, protocol=pickle.DEFAULT_PROTOCOL):
    with guarded_open(path, "wb", overwrite) as f:
        pickle.dump(obj, f, protocol=protocol)


def dump_json(obj, path, overwrite=None, **kw):
    with guarded_open(path, "w", overwrite) as f:
        json.dump(obj, f, **kw)


def save_npy(path, arr, overwrite=None):
    import numpy as np
    if not str(path).endswith(".npy"):
        path = str(path) + ".npy"
    with guarded_open(path, "wb", overwrite) as f:
        np.save(f, arr)


def save_npz(path, overwrite=None, compressed=True, **arrays):
    import numpy as np
    with guarded_open(path, "wb", overwrite) as f:
        (np.savez_compressed if compressed else np.savez)(f, **arrays)


def append_scorecard_rows(path, rows):
    """Back up scorecards.csv (timestamped), append rows, and verify the old content is an unchanged prefix.
    rows: iterable of lists/tuples in column order, or of dicts keyed by the header. Returns the backup path."""
    path = os.fspath(path)
    exists = os.path.exists(path)
    old = open(path, "rb").read() if exists else b""
    bak = None
    if exists:
        bak = _free_backup_name(path)
        shutil.copy2(path, bak)
    text = old.decode("utf-8")
    header = next(csv.reader(io.StringIO(text)), None) if text else None
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    for r in rows:
        if isinstance(r, dict):
            if header is None:
                raise OutputGuardError("dict rows need an existing scorecard header")
            r = [r.get(c, "") for c in header]
        w.writerow(list(r))
    add = buf.getvalue().encode("utf-8")
    lead = b"" if (not old or old.endswith(b"\n")) else b"\n"
    with open(path, "ab" if exists else "xb") as f:
        f.write(lead + add)
    new = open(path, "rb").read()
    if not new.startswith(old) or new[len(old):] != lead + add:
        if bak:
            shutil.copy2(bak, path)
        raise OutputGuardError(f"scorecard append check failed; restored {path} from {bak}")
    return bak
