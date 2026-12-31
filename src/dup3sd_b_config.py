"""Per-game settings for the duplicate-box carry stage.

Input paths, keeper track ids and the single-digit roster numbers live in a config file
rather than in code:

- configs/dup3sd_b.local.json, if it exists (local, not committed), otherwise
- configs/dup3sd_b.example.json (committed, synthetic ids).

Set FHT_DUP3SD_B_CONFIG to load a different file.

The optional "runners" entry names the v6.19c runner and the folder holding the stage scripts.
Relative runner paths are resolved from this folder.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(HERE, "..", "configs")
INPUTS = ("tracks", "boxes", "reads", "bands", "cluster_model", "digit_geometry",
          "extra_digit_geometry", "base_drawn")
CARRY_SOURCES = frozenset(("carry_forward", "carry_backward", "carry_edge", "dup_box",
                           "pan_compensated_rejoin", "single_digit_weighted"))


def config_path():
    env = os.environ.get("FHT_DUP3SD_B_CONFIG")
    if env:
        return env
    local = os.path.join(CONFIG_DIR, "dup3sd_b.local.json")
    if os.path.isfile(local):
        return local
    return os.path.join(CONFIG_DIR, "dup3sd_b.example.json")


def load_config(path=None):
    path = path or config_path()
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    missing = [k for k in INPUTS if k not in data.get("inputs", {})]
    if missing:
        raise ValueError(f"dup3sd_b config {path} is missing inputs {missing}")
    if not isinstance(data.get("single_digits"), list):
        raise ValueError(f"dup3sd_b config {path}: single_digits must be a list")
    for game, g in (data.get("games") or {}).items():
        if not isinstance(g.get("keeper_track_ids", []), list):
            raise ValueError(f"dup3sd_b config {path}: keeper_track_ids of {game} must be a list")
    return data


def input_paths(cfg, root, game):
    """Resolve every input path for one game. A game entry may override any input."""
    paths = dict(cfg["inputs"])
    paths.update((cfg.get("games") or {}).get(game, {}).get("inputs", {}))
    resolved = {k: f"{root}/{v.replace('{game}', game)}" for k, v in paths.items()}
    run = os.environ.get("FHT_RUN_DIR")
    if run:
        rebuilt = os.path.join(run, "digit_reads.pkl")
        if os.path.isfile(rebuilt):
            resolved["reads"] = rebuilt
    return resolved


def keeper_ids(cfg, game):
    return set((cfg.get("games") or {}).get(game, {}).get("keeper_track_ids", []))


def runner_path(cfg, name, default=None):
    path = (cfg.get("runners") or {}).get(name, default)
    if not path:
        raise ValueError(f"dup3sd_b config is missing runners.{name}")
    return os.path.join(HERE, os.path.expanduser(path))


def single_digits(cfg):
    return {str(d) for d in cfg["single_digits"]}


def _label(v):
    return None if v is None else str(v[0] if isinstance(v, tuple) else v)


def _source(v):
    return v[1] if isinstance(v, tuple) and len(v) > 1 else None


def clear_keeper_carries(drawn, keepers):
    """Return a copy of drawn without carried names on keeper tracks, and what was removed."""
    out = dict(drawn)
    removed = []
    for key, v in list(out.items()):
        fi, tid = key
        if tid not in keepers or _label(v) is None:
            continue
        if _source(v) in CARRY_SOURCES:
            removed.append((fi, tid, _label(v), _source(v)))
            out[key] = None
    return out, removed
