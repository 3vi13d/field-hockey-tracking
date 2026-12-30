"""Draw already-named boxes whose confidence is below the renderer cutoff.

The canonical renderer skips every box under 0.30 confidence. A named player can drop
under that cutoff for a few frames and disappear even though the name is known.
Restore those boxes only when the same name is not already drawn in the frame, and
restore at most one box per name. Suppressed duplicates (confidence 0) stay hidden.
"""

MIN_CONF = 0.30
DRAW_CONF = 0.30


def _label_of(v):
    if v is None:
        return None
    if isinstance(v, (tuple, list)):
        return None if not v or v[0] is None else str(v[0])
    return str(v)


def _name(fi, t, drawn):
    name = _label_of(drawn.get((fi, t["track_id"])))
    if name is not None:
        return name
    if t.get("roster_confirmed") and t.get("confirmed_jersey") is not None:
        return str(t["confirmed_jersey"])
    return None


def keep_named(T, D):
    drawn = D["drawn"] if isinstance(D, dict) and "drawn" in D else D
    restored = 0
    frames = []
    for fr in T["frames"]:
        fi = fr["win_frame"]
        visible = set()
        candidates = {}
        for t in fr["tracks"]:
            if t.get("staff"):
                continue
            name = _name(fi, t, drawn)
            if name is None:
                continue
            conf = float(t.get("conf", 1.0))
            if conf >= MIN_CONF:
                visible.add(name)
            elif conf > 0.0 and not t.get("dup_box_suppressed_by"):
                candidates.setdefault(name, []).append(t)
        changed = []
        for name, boxes in candidates.items():
            if name in visible:
                continue
            best = max(boxes, key=lambda t: (float(t.get("conf", 0.0)), -int(t["track_id"])))
            best["low_conf_named_from_conf"] = best.get("conf", 0.0)
            best["conf"] = DRAW_CONF
            changed.append(best["track_id"])
            restored += 1
        if changed:
            frames.append(dict(frame=fi, tracks=changed))
    return dict(restored_frames=restored, frames=frames)
