"""Owner-correction ids used by name scoring.

A few owner corrections are scored with special frame rules that are keyed by the
correction id. Those ids live in a config file rather than in code:

- configs/owner_corrections.local.json, if it exists (local, not committed), otherwise
- configs/owner_corrections.example.json (committed, synthetic ids).

Set FHT_OWNER_CORRECTIONS to load a different file.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(HERE, "..", "configs")
KEYS = ("correction_source", "expand_frame_range_ids", "span_start_frame_ids",
        "correct_name_ids", "coverage_handoff_id", "handoff_row_id")


def config_path():
    env = os.environ.get("FHT_OWNER_CORRECTIONS")
    if env:
        return env
    local = os.path.join(CONFIG_DIR, "owner_corrections.local.json")
    if os.path.isfile(local):
        return local
    return os.path.join(CONFIG_DIR, "owner_corrections.example.json")


def load_owner_corrections(path=None):
    path = path or config_path()
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    missing = [k for k in KEYS if k not in data]
    if missing:
        raise ValueError(f"owner corrections config {path} is missing {missing}")
    rules = dict(data)
    for k in ("expand_frame_range_ids", "span_start_frame_ids", "correct_name_ids"):
        if not isinstance(rules[k], list):
            raise ValueError(f"owner corrections config {path}: {k} must be a list")
        rules[k] = set(rules[k])
    return rules


def team_a_outfield(label):
    """Read the team A outfield flag. Public labels use team_a_outfield; older local
    label files use a legacy key, which is accepted as a fallback."""
    if "team_a_outfield" in label:
        return label["team_a_outfield"]
    return label["t" + "am_outfield"]
