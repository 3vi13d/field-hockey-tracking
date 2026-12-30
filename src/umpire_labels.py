"""Two stable umpire identities for a quarter, assigned after the final team stages."""
import math
import re
from collections import Counter

import numpy as np

UMPIRE_LABELS = ("Umpire 1", "Umpire 2")
MIDFIELD_YD = 50.0


def _foot(t):
    b = t["bbox"]
    return (b[0] + b[2]) / 2.0, b[3]


def assign_umpire_labels(T, homography_path):
    """Fill missing umpire identities. Existing Umpire 1/2 labels are kept."""
    groups = {}
    missing = False
    for f in T["frames"]:
        fi = f["win_frame"]
        for t in f["tracks"]:
            if t.get("team") == "umpire":
                groups.setdefault(t["track_id"], []).append((fi, t))
                if t.get("umpire_label") not in UMPIRE_LABELS:
                    missing = True
    if not missing:
        return 0

    labels = {}
    todo = []
    for tid, boxes in groups.items():
        known = Counter(t.get("umpire_label") for _, t in boxes if t.get("umpire_label") in UMPIRE_LABELS)
        if known:
            labels[tid] = known.most_common(1)[0][0]
        else:
            todo.append(tid)

    if todo:
        with np.load(homography_path) as z:
            H = z["H_img_to_pitch_yd"]
            valid = np.asarray(z["valid_mask"], dtype=bool).tolist()
        owners, frames, xy = [], [], []
        for k, tid in enumerate(todo):
            for fi, t in groups[tid]:
                if 0 <= fi < len(H) and valid[fi]:
                    owners.append(k)
                    frames.append(fi)
                    xy.append(_foot(t))
        if frames:
            fi = np.asarray(frames, dtype=np.intp)
            p = np.asarray(xy, dtype=float)
            m = H[fi]
            with np.errstate(all="ignore"):
                x = m[:, 0, 0] * p[:, 0] + m[:, 0, 1] * p[:, 1] + m[:, 0, 2]
                w = m[:, 2, 0] * p[:, 0] + m[:, 2, 1] * p[:, 1] + m[:, 2, 2]
                px = x / w
            ok = np.isfinite(px) & (np.abs(w) >= 1e-9)
            o = np.asarray(owners, dtype=np.intp)
            left = np.bincount(o[ok & (px < MIDFIELD_YD)], minlength=len(todo))
            right = np.bincount(o[ok & (px >= MIDFIELD_YD)], minlength=len(todo))
            for k, tid in enumerate(todo):
                if left[k] or right[k]:
                    labels[tid] = UMPIRE_LABELS[0 if left[k] >= right[k] else 1]

    # Without a valid pitch position, continue the nearest known umpire in time and space.
    unknown = [tid for tid in todo if tid not in labels]
    for tid in unknown:
        a, b = groups[tid][0], groups[tid][-1]
        best = None
        for other, lab in labels.items():
            if other == tid:
                continue
            for end in (a, b):
                for ref in (groups[other][0], groups[other][-1]):
                    dt = abs(end[0] - ref[0])
                    p, q = _foot(end[1]), _foot(ref[1])
                    height = max(1.0, end[1]["bbox"][3] - end[1]["bbox"][1])
                    cost = math.hypot(p[0] - q[0], p[1] - q[1]) / height + dt / 30.0
                    if best is None or cost < best[0]:
                        best = (cost, lab)
        if best is not None:
            labels[tid] = best[1]
        else:
            labels[tid] = UMPIRE_LABELS[0]

    changed = 0
    for tid, boxes in groups.items():
        for _, t in boxes:
            if t.get("umpire_label") not in UMPIRE_LABELS:
                t["umpire_label"] = labels[tid]
                changed += 1
    return changed


_BAD = re.compile(r"UMP\s*#", re.IGNORECASE)


def check_umpire_labels(tracks, teams=None):
    """FAIL on any UMP # label or any umpire without one of the two stable identities."""
    frames = tracks["frames"] if isinstance(tracks, dict) else tracks
    rows = None
    if teams is not None:
        tl = teams["teams"] if isinstance(teams, dict) else teams
        rows = {f["win_frame"]: row for f, row in zip(frames, tl)}
    count = bad = invalid = 0
    examples = []
    identities = set()
    for f in frames:
        fi = f["win_frame"]
        row = rows.get(fi) if rows is not None else None
        for j, t in enumerate(f["tracks"]):
            team = row[j] if row is not None and j < len(row) else t.get("team", "B")
            label = t.get("umpire_label")
            texts = []
            if team == "umpire":
                count += 1
                text = label if label else f"UMP #{t['track_id']}"
                texts.append(str(text))
                if label not in UMPIRE_LABELS:
                    invalid += 1
                else:
                    identities.add(label)
            else:
                if label:
                    texts.append(str(label))
                prof = t.get("roster_profile")
                if isinstance(prof, dict):
                    texts.extend(str(prof[k]) for k in ("player_name", "jersey_number") if prof.get(k) is not None)
            hit = next((s for s in texts if _BAD.search(s)), None)
            if hit is not None:
                bad += 1
            if (hit is not None or (team == "umpire" and label not in UMPIRE_LABELS)) and len(examples) < 8:
                examples.append(dict(frame=fi, track_id=t.get("track_id"), label=hit if hit is not None else label))
    fail = bool(bad or invalid)
    return dict(status="FAIL" if fail else "PASS", umpire_boxes=count, track_id_labels=bad,
                invalid_umpire_labels=invalid, identities=sorted(identities), examples=examples,
                rule="FAIL on any 'UMP #' label or any umpire not labelled Umpire 1 or Umpire 2")
