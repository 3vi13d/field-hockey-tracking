#!/usr/bin/env python3
"""Two-layer per-match player profile and roster-constrained jersey OCR module.

Layer 1 (Visual Appearance Profile):
  Extracts grass-masked Lab color features per track for:
  - Head/hair band (top 0.00..0.16 of bbox): Lab median + luminance cue (separates light vs dark hair)
  - Shoe/cleat band (bottom 0.88..1.00 of bbox): grass-masked Lab median
  Optionally combines with OSNet ReID embeddings and provides mismatch veto / tie-breaker
  helpers for tracklet stitching (are_profiles_compatible, profile_mismatch_penalty).

Layer 2 (Roster-Constrained Jersey OCR):
  Samples the cleanest, highest-resolution, unoccluded upper-torso crops per track, runs fast
  local CPU OCR (RapidOCR ONNX), restricts candidates strictly to active roster jersey numbers,
  requires multi-frame consensus with margin over runner-up, and enforces strict temporal
  co-occurrence mutual exclusion so no two simultaneous tracks share a jersey number.

CLI usage:
  python src/player_profiles.py --video clip.mp4 --tracks tracks_stitched.json \
      --roster roster.json --out player_profiles.json [--team A]
"""
import argparse
import collections
import json
import math
import re
import time
import cv2
import numpy as np
import safe_output


# ---------------------------------------------------------------------------
# Layer 1: Grass-masked head/hair & shoe/cleat Lab feature extraction
# ---------------------------------------------------------------------------

def grass_mask_ok(crop_bgr):
    """Return boolean mask of non-turf pixels using the repo's standard HSV grass range."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 40, 30), (95, 255, 255))
    green = cv2.dilate(green, np.ones((3, 3), np.uint8))
    return green == 0


def _band_lab_stats(lab_img, mask_ok, y0, y1, x0, x1, min_frac=0.10, min_px=4):
    """Return (lab_median [L, a*, b*], l75) for non-grass pixels in a sub-band, or (None, None)."""
    c = lab_img[y0:y1, x0:x1]
    m = mask_ok[y0:y1, x0:x1]
    if c.size == 0 or int(m.sum()) < max(min_px, int(min_frac * m.size)):
        return None, None
    px = c[m].astype(np.float64)
    lab_med = [
        float(np.median(px[:, 0])),
        float(np.median(px[:, 1])) - 128.0,
        float(np.median(px[:, 2])) - 128.0,
    ]
    l75 = float(np.percentile(px[:, 0], 75))
    return lab_med, l75


def extract_hair_shoe_features(crop_bgr):
    """Extract grass-masked Lab medians for head/hair (top 0..16%) and shoe/cleat (bottom 88..100%).

    Returns dict with keys: hair_lab, hair_l75, shoe_lab (values are 3-float lists / float or None).
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return {"hair_lab": None, "hair_l75": None, "shoe_lab": None}
    h, w = crop_bgr.shape[:2]
    if h < 12 or w < 6:
        return {"hair_lab": None, "hair_l75": None, "shoe_lab": None}

    ok = grass_mask_ok(crop_bgr)
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2Lab)

    # Head/hair band: top 0.00..0.16, central horizontal 0.25..0.75
    hy0, hy1 = 0, max(2, int(round(0.16 * h)))
    hx0, hx1 = int(round(0.25 * w)), max(int(round(0.25 * w)) + 2, int(round(0.75 * w)))
    hair_lab, hair_l75 = _band_lab_stats(lab, ok, hy0, hy1, hx0, hx1, min_frac=0.10, min_px=4)

    # Shoe/cleat band: bottom 0.88..1.00, horizontal 0.15..0.85
    sy0, sy1 = min(h - 2, int(round(0.88 * h))), h
    sx0, sx1 = int(round(0.15 * w)), max(int(round(0.15 * w)) + 2, int(round(0.85 * w)))
    shoe_lab, _ = _band_lab_stats(lab, ok, sy0, sy1, sx0, sx1, min_frac=0.08, min_px=4)

    return {
        "hair_lab": hair_lab,
        "hair_l75": hair_l75,
        "shoe_lab": shoe_lab,
    }


def extract_box_hair_shoe_features(frame_bgr, bbox):
    """Crop bbox from frame_bgr and extract head/hair and shoe/cleat Lab features."""
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    if x2 <= x1 or y2 <= y1:
        return {"hair_lab": None, "hair_l75": None, "shoe_lab": None}
    return extract_hair_shoe_features(frame_bgr[y1:y2, x1:x2])


def aggregate_visual_profile(samples, reid_embeddings=None):
    """Aggregate per-frame visual samples into a robust median Layer-1 track profile."""
    hairs = [s["hair_lab"] for s in samples if s.get("hair_lab") is not None]
    l75s = [s["hair_l75"] for s in samples if s.get("hair_l75") is not None]
    shoes = [s["shoe_lab"] for s in samples if s.get("shoe_lab") is not None]

    hair_lab = [round(float(v), 2) for v in np.median(np.asarray(hairs, dtype=np.float64), axis=0)] if hairs else None
    hair_l75 = round(float(np.median(np.asarray(l75s, dtype=np.float64))), 2) if l75s else None
    shoe_lab = [round(float(v), 2) for v in np.median(np.asarray(shoes, dtype=np.float64), axis=0)] if shoes else None

    reid_emb = None
    if reid_embeddings is not None and len(reid_embeddings) > 0:
        arr = np.asarray(reid_embeddings, dtype=np.float64)
        mean_emb = np.mean(arr, axis=0) if arr.ndim == 2 else arr
        norm = float(np.linalg.norm(mean_emb))
        if norm > 1e-9:
            reid_emb = (mean_emb / norm).astype(np.float32)

    out = {
        "hair_lab": hair_lab,
        "hair_l75": hair_l75,
        "shoe_lab": shoe_lab,
        "n_hair_samples": len(hairs),
        "n_shoe_samples": len(shoes),
    }
    if reid_emb is not None:
        out["reid_emb"] = reid_emb
    return out


def _lab_distance(lab_a, lab_b):
    if lab_a is None or lab_b is None:
        return None
    a = np.asarray(lab_a, dtype=np.float64)
    b = np.asarray(lab_b, dtype=np.float64)
    if a.shape != (3,) or b.shape != (3,) or np.isnan(a).any() or np.isnan(b).any():
        return None
    return float(np.linalg.norm(a - b))


def are_profiles_compatible(
    prof_a,
    prof_b,
    *,
    hair_veto_l_diff=95.0,
    hair_veto_delta_e=110.0,
    shoe_veto_delta_e=130.0,
    min_samples=2,
):
    """Return False when two track profiles clearly belong to different players.

    Hard vetoes:
    1. Conflicting verified jersey numbers.
    2. Strong head/hair appearance mismatch (e.g. blonde vs dark hair: large luminance
       difference AND large Lab distance, or extreme Lab distance).
    3. Extreme shoe/cleat color mismatch when both tracks have sufficient shoe samples.
    """
    if not prof_a or not prof_b:
        return True

    ja = prof_a.get("jersey_number")
    jb = prof_b.get("jersey_number")
    if ja is not None and jb is not None and str(ja).strip() != str(jb).strip():
        return False

    na_h = prof_a.get("n_hair_samples", min_samples)
    nb_h = prof_b.get("n_hair_samples", min_samples)
    if na_h >= min_samples and nb_h >= min_samples:
        d_hair = _lab_distance(prof_a.get("hair_lab"), prof_b.get("hair_lab"))
        if d_hair is not None:
            l_a = prof_a.get("hair_l75") if prof_a.get("hair_l75") is not None else prof_a["hair_lab"][0]
            l_b = prof_b.get("hair_l75") if prof_b.get("hair_l75") is not None else prof_b["hair_lab"][0]
            dl = abs(float(l_a) - float(l_b))
            if (dl >= hair_veto_l_diff and d_hair >= hair_veto_delta_e) or d_hair >= hair_veto_delta_e * 1.35:
                return False

    na_s = prof_a.get("n_shoe_samples", min_samples)
    nb_s = prof_b.get("n_shoe_samples", min_samples)
    if na_s >= min_samples and nb_s >= min_samples:
        d_shoe = _lab_distance(prof_a.get("shoe_lab"), prof_b.get("shoe_lab"))
        if d_shoe is not None and d_shoe >= shoe_veto_delta_e:
            return False

    return True


def profile_mismatch_penalty(
    prof_a,
    prof_b,
    *,
    w_hair=0.45,
    w_shoe=0.20,
    w_reid=0.35,
    hair_scale=65.0,
    shoe_scale=75.0,
    match_bonus=0.15,
    jersey_match_bonus=0.40,
    check_veto=True,
    veto_kwargs=None,
):
    """Compute a soft stitching cost adjustment between two track profiles.

    Returns:
      - None if check_veto is True and profiles fail are_profiles_compatible (hard veto).
      - Float adjustment otherwise: negative boosts compatible fragments, positive penalizes
        appearance differences. Returns 0.0 when no overlapping cues exist.
    """
    if not prof_a or not prof_b:
        return 0.0

    if check_veto and not are_profiles_compatible(prof_a, prof_b, **(veto_kwargs or {})):
        return None

    bonus = 0.0
    ja = prof_a.get("jersey_number")
    jb = prof_b.get("jersey_number")
    if ja is not None and jb is not None and str(ja).strip() == str(jb).strip():
        bonus -= jersey_match_bonus

    num = 0.0
    den = 0.0

    d_hair = _lab_distance(prof_a.get("hair_lab"), prof_b.get("hair_lab"))
    if d_hair is not None:
        num += w_hair * min(1.5, d_hair / max(1e-6, hair_scale))
        den += w_hair

    d_shoe = _lab_distance(prof_a.get("shoe_lab"), prof_b.get("shoe_lab"))
    if d_shoe is not None:
        num += w_shoe * min(1.5, d_shoe / max(1e-6, shoe_scale))
        den += w_shoe

    ea = prof_a.get("reid_emb")
    eb = prof_b.get("reid_emb")
    if ea is not None and eb is not None:
        ea_v = np.asarray(ea, dtype=np.float64)
        eb_v = np.asarray(eb, dtype=np.float64)
        na, nb = float(np.linalg.norm(ea_v)), float(np.linalg.norm(eb_v))
        if na > 1e-9 and nb > 1e-9:
            cos_d = max(0.0, 1.0 - float(np.dot(ea_v, eb_v) / (na * nb)))
            num += w_reid * min(1.5, cos_d / 0.5)
            den += w_reid

    if den <= 0.0:
        return bonus

    dist = num / den
    if dist < 0.25:
        adj = -match_bonus * (0.25 - dist) / 0.25
    else:
        adj = dist - 0.25
    return float(adj + bonus)


# ---------------------------------------------------------------------------
# Layer 2: Generic roster loading, clean crop selection, OCR & consensus
# ---------------------------------------------------------------------------

def _normalize_jersey(val):
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    if s.isdigit():
        s = str(int(s))
    return s


def load_roster(path, include_inactive=False):
    """Load a team roster JSON into a normalized lookup structure.

    Supports:
    - Structured team roster schema:
      {"team": ..., "kit_color": ..., "players": {"1": {"first_name": ..., "last_name": ..., "role": ...}},
       "goalkeepers": [{"first_name": ..., "last_name": ..., "jersey": ...}],
       "inactive": [{"jersey": ..., "status": ...}]}
    - Simple dict schema:
      {"team": "A", "players": {"12": "Player 12"}} or {"12": "Player 12"}
    - List schema:
      {"players": [{"jersey": "12", "name": "Player 12"}, ...]}
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    players = {}
    inactive_jerseys = set()

    if isinstance(raw, dict) and "players" in raw:
        team_name = str(raw.get("team", ""))
        kit_color = str(raw.get("kit_color", ""))
        raw_players = raw["players"]
        if isinstance(raw_players, dict):
            for k, v in raw_players.items():
                num = _normalize_jersey(k)
                if num is None:
                    continue
                if isinstance(v, dict):
                    fn = str(v.get("first_name", "")).strip()
                    ln = str(v.get("last_name", "")).strip()
                    name = str(v.get("name", "")).strip() or f"{fn} {ln}".strip()
                    players[num] = {
                        "name": name,
                        "first_name": fn or name,
                        "last_name": ln,
                        "role": str(v.get("role", "field")),
                    }
                else:
                    name = str(v).strip()
                    players[num] = {"name": name, "first_name": name, "last_name": "", "role": "field"}
        elif isinstance(raw_players, list):
            for entry in raw_players:
                if not isinstance(entry, dict):
                    continue
                num = _normalize_jersey(entry.get("jersey") or entry.get("number"))
                if num is None:
                    continue
                fn = str(entry.get("first_name", "")).strip()
                ln = str(entry.get("last_name", "")).strip()
                name = str(entry.get("name", "")).strip() or f"{fn} {ln}".strip()
                players[num] = {
                    "name": name,
                    "first_name": fn or name,
                    "last_name": ln,
                    "role": str(entry.get("role", "field")),
                }

        for gk in raw.get("goalkeepers", []) or []:
            if not isinstance(gk, dict):
                continue
            num = _normalize_jersey(gk.get("jersey"))
            if num is not None and num not in players:
                fn = str(gk.get("first_name", "")).strip()
                ln = str(gk.get("last_name", "")).strip()
                name = str(gk.get("name", "")).strip() or f"{fn} {ln}".strip()
                players[num] = {"name": name, "first_name": fn or name, "last_name": ln, "role": "goalkeeper"}

        for inact in raw.get("inactive", []) or []:
            if isinstance(inact, dict):
                num = _normalize_jersey(inact.get("jersey"))
            else:
                num = _normalize_jersey(inact)
            if num is not None:
                inactive_jerseys.add(num)
    elif isinstance(raw, dict):
        team_name = ""
        kit_color = ""
        for k, v in raw.items():
            num = _normalize_jersey(k)
            if num is None:
                continue
            name = str(v.get("name", "")).strip() if isinstance(v, dict) else str(v).strip()
            players[num] = {"name": name, "first_name": name, "last_name": "", "role": "field"}
    else:
        raise ValueError(f"Unsupported roster JSON format in {path}")

    if include_inactive:
        active_jerseys = set(players.keys())
    else:
        active_jerseys = {num for num in players.keys() if num not in inactive_jerseys}

    return {
        "team_name": team_name,
        "kit_color": kit_color,
        "players": players,
        "active_jerseys": active_jerseys,
        "inactive_jerseys": inactive_jerseys,
    }


def _bbox_iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, aa + ba - inter)


def extract_torso_crop(frame_bgr, bbox, y_lo=0.16, y_hi=0.58, x_lo=0.10, x_hi=0.90):
    """Extract upper-torso crop where jersey numbers appear."""
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = x2 - x1
    bh = y2 - y1
    if bw < 6 or bh < 12:
        return None
    tx1 = max(0, int(round(x1 + x_lo * bw)))
    tx2 = min(w_img, int(round(x1 + x_hi * bw)))
    ty1 = max(0, int(round(y1 + y_lo * bh)))
    ty2 = min(h_img, int(round(y1 + y_hi * bh)))
    if tx2 <= tx1 + 4 or ty2 <= ty1 + 4:
        return None
    return frame_bgr[ty1:ty2, tx1:tx2]


def crop_sharpness(crop_bgr):
    """Laplacian variance sharpness score of a BGR crop."""
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_valid_jersey_candidates(ocr_results, valid_jerseys, min_conf=0.65, min_single_digit_conf=0.80):
    """Filter raw OCR (text, conf) tuples down to valid roster jersey numbers.

    Returns list of (jersey_str, conf) tuples.
    """
    if not ocr_results:
        return []
    hits = []
    for item in ocr_results:
        if item is None or len(item) < 2:
            continue
        # RapidOCR returns [box, text, score]; tests may pass (text, score)
        if len(item) >= 3 and not isinstance(item[0], str):
            text, conf = str(item[1]), float(item[2])
        else:
            text, conf = str(item[0]), float(item[1])
        tokens = re.findall(r"\d+", text)
        for tok in tokens:
            num = _normalize_jersey(tok)
            if num is None or num not in valid_jerseys:
                continue
            req = min_single_digit_conf if len(num) == 1 else min_conf
            if conf >= req:
                hits.append((num, conf))
    return hits


class JerseyOCRReader:
    """Fast local CPU jersey number reader backed by RapidOCR ONNX."""

    def __init__(self, target_height=180, max_height=220, border_px=8, enable_clahe_fallback=False):
        from rapidocr_onnxruntime import RapidOCR
        self.ocr = RapidOCR(use_angle_cls=False)
        self.target_height = target_height
        self.max_height = max_height
        self.border_px = border_px
        self.enable_clahe_fallback = enable_clahe_fallback

    def _prepare(self, crop_bgr):
        h, w = crop_bgr.shape[:2]
        if h < self.target_height:
            scale = self.target_height / float(max(1, h))
            img = cv2.resize(crop_bgr, (max(8, int(round(w * scale))), self.target_height),
                             interpolation=cv2.INTER_CUBIC)
        elif h > self.max_height:
            scale = self.max_height / float(h)
            img = cv2.resize(crop_bgr, (max(8, int(round(w * scale))), self.max_height),
                             interpolation=cv2.INTER_AREA)
        else:
            img = crop_bgr
        if self.border_px > 0:
            img = cv2.copyMakeBorder(
                img, self.border_px, self.border_px, self.border_px, self.border_px,
                cv2.BORDER_REPLICATE,
            )
        return img

    @staticmethod
    def _enhance_contrast(img_bgr):
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
        l_eq = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_Lab2BGR)

    def read_crop(self, crop_bgr, valid_jerseys, min_conf=0.65, min_single_digit_conf=0.80):
        """Return list of (jersey_str, conf) hits for a single torso crop."""
        if crop_bgr is None or crop_bgr.size == 0:
            return []
        img = self._prepare(crop_bgr)
        res, _ = self.ocr(img, use_det=True, use_cls=False, use_rec=True)
        hits = extract_valid_jersey_candidates(
            res, valid_jerseys, min_conf=min_conf, min_single_digit_conf=min_single_digit_conf
        )
        if hits or not self.enable_clahe_fallback:
            return hits
        eq = self._enhance_contrast(img)
        res2, _ = self.ocr(eq, use_det=True, use_cls=False, use_rec=True)
        return extract_valid_jersey_candidates(
            res2, valid_jerseys, min_conf=min_conf, min_single_digit_conf=min_single_digit_conf
        )


def resolve_track_consensus(
    reads,
    *,
    min_votes=2,
    min_mean_conf=0.72,
    min_vote_share=0.55,
    min_margin=1.5,
    two_digit_bonus=1.2,
):
    """Resolve multi-frame OCR reads [(frame, jersey_str, conf), ...] into one consensus jersey.

    Returns dict {"jersey_number", "confidence", "n_votes", "vote_score", "votes_by_number"}
    or None if the reads do not meet consensus criteria.
    """
    if not reads:
        return None

    # Deduplicate per-frame to avoid counting duplicate detections on the same frame twice
    best_per_frame_num = {}
    for frame_idx, num, conf in reads:
        key = (int(frame_idx), str(num))
        if key not in best_per_frame_num or float(conf) > best_per_frame_num[key]:
            best_per_frame_num[key] = float(conf)

    by_num = collections.defaultdict(list)
    for (_, num), conf in best_per_frame_num.items():
        by_num[num].append(conf)

    scored = []
    total_weight = 0.0
    for num, confs in by_num.items():
        bonus = two_digit_bonus if len(num) >= 2 else 1.0
        w = float(sum(confs)) * bonus
        total_weight += w
        scored.append((w, len(confs), float(np.mean(confs)), num))
    scored.sort(reverse=True)

    top_w, top_n, top_mean, top_num = scored[0]
    runner_w = scored[1][0] if len(scored) > 1 else 0.0
    share = top_w / max(1e-9, total_weight)

    if top_n < min_votes:
        return None
    if top_mean < min_mean_conf:
        return None
    if share < min_vote_share:
        return None
    if runner_w > 0.0 and top_w < min_margin * runner_w:
        return None

    return {
        "jersey_number": top_num,
        "confidence": round(top_mean, 4),
        "n_votes": int(top_n),
        "vote_score": round(top_w, 4),
        "vote_share": round(share, 4),
        "votes_by_number": {num: len(confs) for num, confs in by_num.items()},
    }


def count_cooccurrence_conflicts(track_frames, assignments):
    """Count pairs of tracks sharing both the same jersey number and >= 1 video frame."""
    by_jersey = collections.defaultdict(list)
    for tid, info in assignments.items():
        num = info.get("jersey_number")
        if num is not None:
            by_jersey[str(num)].append(tid)
    conflicts = 0
    for num, tids in by_jersey.items():
        for i in range(len(tids)):
            fi = track_frames.get(tids[i], set())
            for j in range(i + 1, len(tids)):
                fj = track_frames.get(tids[j], set())
                if fi and fj and not fi.isdisjoint(fj):
                    conflicts += 1
    return conflicts


def enforce_cooccurrence_exclusion(track_frames, assignments):
    """Enforce strict temporal co-occurrence mutual exclusion across assigned tracks.

    If two tracks appear in any common frame and hold the same jersey number, the track with
    the stronger consensus (higher vote_score, n_votes, confidence) keeps the number and the
    weaker track is demoted to unassigned (jersey_number=None, player_name=None).

    Returns (updated_assignments, n_demoted).
    """
    out = {tid: dict(info) for tid, info in assignments.items()}
    assigned_tids = [tid for tid, info in out.items() if info.get("jersey_number") is not None]
    assigned_tids.sort(
        key=lambda tid: (
            float(out[tid].get("vote_score", out[tid].get("n_votes", 0) * out[tid].get("confidence", 0.0))),
            int(out[tid].get("n_votes", 0)),
            float(out[tid].get("confidence", 0.0)),
        ),
        reverse=True,
    )

    kept_by_jersey = collections.defaultdict(list)
    n_demoted = 0
    for tid in assigned_tids:
        num = str(out[tid]["jersey_number"])
        frames_i = track_frames.get(tid, set())
        conflict_tid = None
        for other_tid in kept_by_jersey[num]:
            frames_j = track_frames.get(other_tid, set())
            if frames_i and frames_j and not frames_i.isdisjoint(frames_j):
                conflict_tid = other_tid
                break
        if conflict_tid is None:
            kept_by_jersey[num].append(tid)
        else:
            out[tid]["jersey_number"] = None
            out[tid]["player_name"] = None
            out[tid]["confidence"] = 0.0
            out[tid]["n_votes"] = 0
            out[tid]["demoted_reason"] = f"cooccurrence_conflict_with_{conflict_tid}"
            n_demoted += 1

    return out, n_demoted


# ---------------------------------------------------------------------------
# End-to-end pipeline on tracks_stitched.json + video + roster
# ---------------------------------------------------------------------------

def select_sampling_plan(
    tracks_data,
    *,
    target_team="A",
    n_visual_samples=12,
    ocr_pool_size=18,
    min_box_h=90.0,
    min_box_w=20.0,
    min_det_conf=0.40,
    max_occlusion_iou=0.10,
    min_frame_step=5,
):
    """Build a single-pass frame sampling plan for Layer 1 visual features and Layer 2 OCR.

    Returns:
      track_frames: dict[tid -> set[frame_idx]]
      track_team: dict[tid -> majority team label]
      visual_need: dict[frame_idx -> list[(tid, bbox)]]
      ocr_need: dict[frame_idx -> list[(tid, bbox, box_h)]]
    """
    track_obs = collections.defaultdict(list)  # tid -> list[(frame, bbox, conf, max_other_iou)]
    track_teams = collections.defaultdict(collections.Counter)
    track_frames = collections.defaultdict(set)

    for f in tracks_data.get("frames", []):
        wf = int(f["win_frame"])
        trks = f.get("tracks", [])
        bboxes = [t["bbox"] for t in trks]
        n = len(trks)
        for idx, t in enumerate(trks):
            tid = int(t["track_id"])
            bb = bboxes[idx]
            conf = float(t.get("conf", 1.0))
            tm = t.get("team", "B")
            track_teams[tid][tm] += 1
            track_frames[tid].add(wf)
            max_iou = 0.0
            for j in range(n):
                if j == idx:
                    continue
                iou = _bbox_iou(bb, bboxes[j])
                if iou > max_iou:
                    max_iou = iou
            track_obs[tid].append((wf, bb, conf, max_iou))

    track_team = {tid: c.most_common(1)[0][0] for tid, c in track_teams.items()}
    visual_need = collections.defaultdict(list)
    ocr_need = collections.defaultdict(list)

    for tid, obs in track_obs.items():
        obs.sort(key=lambda x: x[0])
        # Layer 1 visual samples: prefer unoccluded frames, spread evenly across track
        clean_vis = [o for o in obs if o[3] <= max_occlusion_iou and o[2] >= min_det_conf]
        pool_vis = clean_vis if len(clean_vis) >= 3 else obs
        if pool_vis:
            idxs = np.unique(
                np.linspace(0, len(pool_vis) - 1, min(n_visual_samples, len(pool_vis))).round().astype(int)
            )
            for k in idxs:
                wf, bb, _, _ = pool_vis[k]
                visual_need[wf].append((tid, bb))

        # Layer 2 OCR candidate pool: target team only, clean, large enough, temporally spread
        if target_team is not None and track_team.get(tid) != target_team:
            continue
        if len(obs) < 15:
            continue
        cands = []
        for wf, bb, conf, max_iou in obs:
            bh = float(bb[3] - bb[1])
            bw = float(bb[2] - bb[0])
            if conf < min_det_conf or max_iou > max_occlusion_iou:
                continue
            if bh < min_box_h or bw < min_box_w:
                continue
            cands.append((bh, wf, bb))
        if not cands:
            continue
        # Temporally stratified selection: divide clean frames into time bins so we capture
        # multiple body orientations across the track instead of one near-camera burst.
        cands.sort(key=lambda x: x[1])  # sort by frame
        if len(cands) <= ocr_pool_size:
            picked = cands
        else:
            bins = np.array_split(np.arange(len(cands)), ocr_pool_size)
            picked = []
            for b_idxs in bins:
                if len(b_idxs) == 0:
                    continue
                best_i = max(b_idxs, key=lambda idx: cands[idx][0])
                picked.append(cands[best_i])
        for bh, wf, bb in picked:
            ocr_need[wf].append((tid, bb, bh))

    return track_frames, track_team, visual_need, ocr_need


def build_player_profiles(
    video_path,
    tracks_data,
    roster_path=None,
    *,
    target_team="A",
    n_visual_samples=12,
    ocr_pool_size=20,
    max_ocr_crops=10,
    min_box_h=80.0,
    max_occlusion_iou=0.10,
    min_ocr_conf=0.65,
    min_single_digit_conf=0.80,
    min_votes=2,
    min_mean_conf=0.72,
    min_vote_share=0.55,
    min_margin=1.5,
    enable_clahe_fallback=False,
    ocr_reader=None,
):
    """Run two-layer player profiling (Layer 1 visual + Layer 2 roster-constrained OCR).

    Returns a JSON-serializable dict with 'summary' and 'tracks' (mapping str(track_id) to
    {jersey_number, player_name, confidence, n_votes, hair_lab, shoe_lab, ...}).
    """
    t_start = time.perf_counter()
    roster = load_roster(roster_path) if roster_path else None
    valid_jerseys = roster["active_jerseys"] if roster else set()

    track_frames, track_team, visual_need, ocr_need = select_sampling_plan(
        tracks_data,
        target_team=target_team if roster else None,
        n_visual_samples=n_visual_samples,
        ocr_pool_size=ocr_pool_size if roster else 0,
        min_box_h=min_box_h,
        max_occlusion_iou=max_occlusion_iou,
    )

    all_need_frames = set(visual_need.keys()) | (set(ocr_need.keys()) if roster else set())
    max_need_frame = max(all_need_frames) if all_need_frames else -1

    vis_samples = collections.defaultdict(list)
    ocr_crops_pool = collections.defaultdict(list)  # tid -> list[(score, wf, crop_bgr)]

    t_vid0 = time.perf_counter()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frame_idx = 0
    while frame_idx <= max_need_frame:
        if frame_idx in all_need_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx in visual_need:
                for tid, bb in visual_need[frame_idx]:
                    vis_samples[tid].append(extract_box_hair_shoe_features(frame, bb))
            if roster and frame_idx in ocr_need:
                for tid, bb, bh in ocr_need[frame_idx]:
                    crop = extract_torso_crop(frame, bb)
                    if crop is not None:
                        sharp = crop_sharpness(crop)
                        score = float(bh) * math.sqrt(max(1.0, sharp))
                        ocr_crops_pool[tid].append((score, frame_idx, crop))
        else:
            if not cap.grab():
                break
        frame_idx += 1
    cap.release()
    video_time_s = time.perf_counter() - t_vid0

    # Aggregate Layer 1 visual profiles for all tracks
    profiles = {}
    for tid in sorted(track_frames.keys()):
        vp = aggregate_visual_profile(vis_samples.get(tid, []))
        profiles[tid] = {
            "jersey_number": None,
            "player_name": None,
            "confidence": 0.0,
            "n_votes": 0,
            "hair_lab": vp["hair_lab"],
            "hair_l75": vp["hair_l75"],
            "shoe_lab": vp["shoe_lab"],
            "n_hair_samples": vp["n_hair_samples"],
            "n_shoe_samples": vp["n_shoe_samples"],
            "team": track_team.get(tid, "B"),
            "n_frames": len(track_frames[tid]),
        }

    # Layer 2: Run OCR on top-K sharpest/largest torso crops per candidate track
    t_ocr0 = time.perf_counter()
    n_ocr_crops = 0
    n_ocr_hits = 0
    if roster and valid_jerseys and ocr_crops_pool:
        reader = ocr_reader or JerseyOCRReader(enable_clahe_fallback=enable_clahe_fallback)
        for tid, pool in sorted(ocr_crops_pool.items()):
            pool.sort(key=lambda x: x[0], reverse=True)
            selected = pool[:max_ocr_crops]
            reads = []
            for _, wf, crop in selected:
                n_ocr_crops += 1
                hits = reader.read_crop(
                    crop,
                    valid_jerseys,
                    min_conf=min_ocr_conf,
                    min_single_digit_conf=min_single_digit_conf,
                )
                for num, conf in hits:
                    reads.append((wf, num, conf))
                    n_ocr_hits += 1
            cons = resolve_track_consensus(
                reads,
                min_votes=min_votes,
                min_mean_conf=min_mean_conf,
                min_vote_share=min_vote_share,
                min_margin=min_margin,
            )
            if cons is not None:
                num = cons["jersey_number"]
                pinfo = roster["players"].get(num, {})
                profiles[tid]["jersey_number"] = num
                profiles[tid]["player_name"] = pinfo.get("name") or None
                profiles[tid]["confidence"] = cons["confidence"]
                profiles[tid]["n_votes"] = cons["n_votes"]
                profiles[tid]["vote_score"] = cons["vote_score"]
                profiles[tid]["vote_share"] = cons["vote_share"]
    ocr_time_s = time.perf_counter() - t_ocr0

    # Strict temporal co-occurrence mutual exclusion
    profiles, n_demoted = enforce_cooccurrence_exclusion(track_frames, profiles)
    n_conflicts = count_cooccurrence_conflicts(track_frames, profiles)

    total_time_s = time.perf_counter() - t_start
    n_total_frames = len(tracks_data.get("frames", []))
    target_tids = [tid for tid, p in profiles.items() if p["team"] == target_team]
    assigned_tids = [tid for tid, p in profiles.items() if p["jersey_number"] is not None]
    unique_jerseys = sorted({profiles[tid]["jersey_number"] for tid in assigned_tids}, key=lambda x: int(x) if x.isdigit() else 999)

    summary = {
        "n_frames": n_total_frames,
        "n_tracks": len(profiles),
        "target_team": target_team,
        "n_target_team_tracks": len(target_tids),
        "n_assigned_tracks": len(assigned_tids),
        "n_unique_jerseys": len(unique_jerseys),
        "unique_jerseys": unique_jerseys,
        "n_ocr_crops": n_ocr_crops,
        "n_ocr_hits": n_ocr_hits,
        "n_cooccurrence_demoted": n_demoted,
        "n_cooccurrence_conflicts": n_conflicts,
        "video_time_s": round(video_time_s, 3),
        "ocr_time_s": round(ocr_time_s, 3),
        "total_time_s": round(total_time_s, 3),
        "ms_per_frame": round(1000.0 * total_time_s / max(1, n_total_frames), 3),
    }
    return {
        "summary": summary,
        "tracks": {str(tid): profiles[tid] for tid in sorted(profiles.keys())},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="source video path")
    ap.add_argument("--tracks", required=True, help="stitched tracks JSON")
    ap.add_argument("--roster", default=None, help="optional team roster JSON for Layer 2 jersey OCR")
    ap.add_argument("--out", required=True, help="output player_profiles.json path")
    ap.add_argument("--team", default="A", help="target team label for roster-constrained OCR (default: A)")
    ap.add_argument("--n_visual_samples", type=int, default=12)
    ap.add_argument("--ocr_pool_size", type=int, default=18)
    ap.add_argument("--max_ocr_crops", type=int, default=10)
    ap.add_argument("--min_box_h", type=float, default=90.0)
    ap.add_argument("--max_occlusion_iou", type=float, default=0.10)
    ap.add_argument("--min_ocr_conf", type=float, default=0.65)
    ap.add_argument("--min_single_digit_conf", type=float, default=0.80)
    ap.add_argument("--min_votes", type=int, default=2)
    ap.add_argument("--min_mean_conf", type=float, default=0.72)
    ap.add_argument("--min_vote_share", type=float, default=0.55)
    ap.add_argument("--min_margin", type=float, default=1.5)
    ap.add_argument("--clahe_fallback", action="store_true")
    safe_output.add_cli_args(ap)
    a = ap.parse_args()
    safe_output.configure_cli(a, [getattr(a, 'out', None)])

    with open(a.tracks, "r", encoding="utf-8") as f:
        tracks_data = json.load(f)

    result = build_player_profiles(
        a.video,
        tracks_data,
        roster_path=a.roster,
        target_team=a.team,
        n_visual_samples=a.n_visual_samples,
        ocr_pool_size=a.ocr_pool_size,
        max_ocr_crops=a.max_ocr_crops,
        min_box_h=a.min_box_h,
        max_occlusion_iou=a.max_occlusion_iou,
        min_ocr_conf=a.min_ocr_conf,
        min_single_digit_conf=a.min_single_digit_conf,
        min_votes=a.min_votes,
        min_mean_conf=a.min_mean_conf,
        min_vote_share=a.min_vote_share,
        min_margin=a.min_margin,
        enable_clahe_fallback=a.clahe_fallback,
    )
    import os as _os
    _override = _os.path.join(_os.path.dirname(_os.path.abspath(a.out)), "player_profiles_roster_override.json")
    if not _os.path.isfile(_override):
        _override = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "player_profiles_roster_override.json")
    if _os.path.isfile(_override):
        with open(_override, encoding="utf-8") as _f:
            _add = json.load(_f)["add"]
        result["summary"]["roster_additions"] = _add
    with safe_output.cli_open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
