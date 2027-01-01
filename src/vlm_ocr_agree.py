"""Optional VLM + RapidOCR agreement stage for unnamed outfield tracks.

Off by default; enabled via --vlm-ocr-agree in rules_umpire.py.
Queries GPT-4o on a compact multi-frame torso strip for still-unnamed team-A
outfield pieces that already have at least one clean non-overlapping RapidOCR
roster read, and accepts the GPT-4o number ONLY when it agrees with RapidOCR.

Responses are cached to disk so re-runs cost $0 and make 0 API calls.
No track, frame, player or colour is hardcoded; valid outfield numbers and
goalkeeper-only exclusions are read from the roster file.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import base64
import json
import os
import re
import time
import urllib.request

import cv2
import numpy as np

import drawn_names_to_tracks as dnt
import gk_only_names as gko
import rescue_role_prior as rrp
import split_tracks as st

PROMPT_VERSION = "v1"
DEFAULT_MODEL = "gpt-4o"
# OpenAI gpt-4o pricing ($2.50 / 1M input tokens, $10.00 / 1M output tokens)
COST_PER_1M_IN = 2.50
COST_PER_1M_OUT = 10.00


def _iou(a, b):
    x1 = a[0] if a[0] > b[0] else b[0]
    y1 = a[1] if a[1] > b[1] else b[1]
    x2 = a[2] if a[2] < b[2] else b[2]
    y2 = a[3] if a[3] < b[3] else b[3]
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0.0 else 0.0


def _label(v):
    if v is None:
        return None
    if isinstance(v, (tuple, list)):
        return None if not v or v[0] is None else str(v[0])
    return str(v)


def _valid_outfield_numbers(root):
    gk = set(gko.goalkeeper_only_numbers(root).keys())
    roster = {str(k) for k, v in dnt.roster_names(root).items() if v[1] in (None, "A")}
    return roster - gk, gk


def _prompt(valid_numbers):
    nums = ", ".join(sorted(valid_numbers, key=lambda x: int(x) if x.isdigit() else 999))
    return (
        "This image shows ONE field hockey player: the leftmost tile is the full player for context, "
        "followed by up to 5 zoomed chest/back torso frames of the SAME player track. "
        "Read the jersey number printed on their chest or back ONLY if you can genuinely read ALL digits clearly. "
        f"Valid outfield jersey numbers for this team are: {nums}. "
        "CRITICAL: If a 2-digit number is partially occluded (you only see one digit and another might be hidden), "
        "or if the digits are blurry/small/ambiguous, or if two different players appear in the strip, return NONE. "
        'Reply ONLY with strict JSON: {"number": "<digits or NONE>", "confidence": "high|medium|low", "reason": "<brief>"}'
    )


def _build_strip_jpeg(video_frames, box_by_ft, tid, sample_frames, mid_frame):
    tiles = []
    full_ctx = None
    for fi in sample_frames:
        img = video_frames.get(fi)
        bb = box_by_ft.get((fi, tid))
        if img is None or bb is None:
            continue
        H, W = img.shape[:2]
        x1, y1, x2, y2 = bb
        h, w = y2 - y1, x2 - x1
        if h <= 2 or w <= 2:
            continue
        torso = img[max(0, int(y1 + 0.12 * h)):min(H, int(y1 + 0.58 * h)),
                    max(0, int(x1 + 0.08 * w)):min(W, int(x2 - 0.08 * w))]
        if torso.size == 0:
            continue
        th, tw = torso.shape[:2]
        nw = max(60, min(220, int(round(tw * 200.0 / max(1, th)))))
        tile = cv2.resize(torso, (nw, 200), interpolation=cv2.INTER_CUBIC)
        blur = cv2.GaussianBlur(tile, (0, 0), 1.0)
        sharp = cv2.addWeighted(tile, 1.35, blur, -0.35, 0)
        tiles.append(sharp)
        if fi == mid_frame or full_ctx is None:
            px1, py1 = max(0, int(x1 - 0.15 * w)), max(0, int(y1 - 0.10 * h))
            px2, py2 = min(W, int(x2 + 0.15 * w)), min(H, int(y2 + 0.10 * h))
            full = img[py1:py2, px1:px2]
            if full.size > 0:
                fh, fw = full.shape[:2]
                fnw = max(50, min(180, int(round(fw * 200.0 / max(1, fh)))))
                full_ctx = cv2.resize(full, (fnw, 200), interpolation=cv2.INTER_CUBIC)
    if not tiles:
        return None
    all_tiles = ([full_ctx] if full_ctx is not None else []) + tiles
    sep = np.full((200, 2, 3), 240, dtype=np.uint8)
    parts = []
    for idx, tl in enumerate(all_tiles):
        if idx > 0:
            parts.append(sep)
        parts.append(tl)
    strip = cv2.hconcat(parts)
    ok, buf = cv2.imencode(".jpg", strip, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return bytes(buf) if ok else None


def _call_openai(jpg_bytes, prompt_text, model=DEFAULT_MODEL, api_key=None):
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    b64 = base64.b64encode(jpg_bytes).decode("ascii")
    body = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 120,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}},
        ]}],
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            txt = res["choices"][0]["message"]["content"].strip()
            m = re.search(r"\{.*\}", txt, re.S)
            parsed = json.loads(m.group(0)) if m else {"number": "NONE", "confidence": "low", "reason": txt}
            u = res.get("usage") or {}
            parsed["prompt_tokens"] = int(u.get("prompt_tokens", 0))
            parsed["completion_tokens"] = int(u.get("completion_tokens", 0))
            return parsed
        except Exception as e:
            if attempt == 2:
                return {"number": "NONE", "confidence": "low", "reason": f"ERR:{e}",
                        "prompt_tokens": 0, "completion_tokens": 0}
            time.sleep(2.0 * (attempt + 1))


def _load_cache(path):
    if path and os.path.isfile(path):
        try:
            with open(path) as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _save_cache(path, data):
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _select_sample_frames(clean_frames, read_frames_with_conf, max_frames=5):
    """Pick up to 5 clean frames, prioritizing high-confidence RapidOCR read frames."""
    if not clean_frames:
        return []
    clean_set = set(clean_frames)
    # Sort read frames by confidence desc, deduplicate with spacing >= 3 frames
    picked = []
    for fi, cf in sorted(read_frames_with_conf, key=lambda x: (-x[1], x[0])):
        if fi in clean_set and all(abs(fi - p) >= 3 for p in picked):
            picked.append(fi)
            if len(picked) >= min(3, max_frames):
                break
    # Fill remaining slots evenly across clean_frames
    if len(picked) < max_frames:
        idxs = np.linspace(0, len(clean_frames) - 1, min(max_frames, len(clean_frames)), dtype=int)
        for idx in idxs:
            fi = clean_frames[int(idx)]
            if fi not in picked:
                picked.append(fi)
            if len(picked) >= max_frames:
                break
    return sorted(picked)


def _decode_video_frames(video_path, needed_frames):
    if not video_path or not os.path.isfile(video_path) or not needed_frames:
        return {}
    cap = cv2.VideoCapture(video_path)
    out = {}
    for fi in sorted(needed_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, img = cap.read()
        if ok and img is not None:
            out[fi] = img
    cap.release()
    return out



def _nanmed(X):
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[None, :]
    out = np.empty(X.shape[1])
    for c in range(X.shape[1]):
        col = X[:, c]
        col = col[~np.isnan(col)]
        n = col.size
        if n == 0:
            out[c] = np.nan
            continue
        col = np.sort(col)
        out[c] = col[n // 2] if n % 2 else 0.5 * (col[n // 2 - 1] + col[n // 2])
    return out


def _cluster_label(vec, part, chroma_only=False):
    if vec is None or np.isnan(vec).any():
        return None
    mu = np.asarray(part["mu"], float)
    sd = np.asarray(part["sd"], float)
    C = np.asarray(part["centres"], float)
    team_c = part["team"]
    z = (vec - mu) / sd
    if chroma_only:
        # CIELAB (a*, b*) only: shadow drops luminance L*, which can pull a shadowed
        # away-kit player toward a darker home cluster in full 3D Lab.
        z = z[1:3]
        C = C[:, 1:3]
    d = ((z[None, :] - C) ** 2).sum(1)
    return team_c[int(d.argmin())]


def _load_kit_gate(bands_path):
    """Load the exact bands + cluster_model used by lookup_gate.py."""
    if not bands_path or not os.path.isfile(bands_path):
        return None
    model_path = bands_path.replace("_bands.npz", "_cluster_model.json")
    if not os.path.isfile(model_path):
        return None
    with np.load(bands_path) as z:
        rows = z["rows"]
    with open(model_path) as f:
        model = json.load(f)
    by_tid = defaultdict(list)
    for i in range(len(rows)):
        by_tid[int(rows[i, 1])].append((int(rows[i, 0]), i))
    return dict(rows=rows, by_tid=by_tid, model=model)


def _piece_passes_kit_gate(kit_gate, tid, f0, f1):
    """Exact same piece-median shirt & sock rule as lookup_gate.py."""
    if kit_gate is None:
        return True
    idxs = [i for fi, i in kit_gate["by_tid"].get(tid, ()) if f0 <= fi <= f1]
    if not idxs:
        return True
    rows = kit_gate["rows"][idxs]
    sh = _cluster_label(_nanmed(rows[:, 4:7]), kit_gate["model"]["shirt"])
    so = _cluster_label(_nanmed(rows[:, 10:13]), kit_gate["model"]["sock"])
    if sh is None and so is None:
        return True
    if sh is None:
        return so == "A"
    if so is None:
        return sh == "A"
    if not (sh == "A" and so == "A"):
        return False
    # Shadow-invariant guard: if both shirt and sock chromaticity (a*, b*)
    # classify as away (B), reject even if low L* pulled 3D Lab toward A.
    sh_c = _cluster_label(_nanmed(rows[:, 4:7]), kit_gate["model"]["shirt"], chroma_only=True)
    so_c = _cluster_label(_nanmed(rows[:, 10:13]), kit_gate["model"]["sock"], chroma_only=True)
    if sh_c == "B" and so_c == "B":
        return False
    return True

def apply(
    T,
    D,
    raw_reads,
    video_path,
    root,
    *,
    cache_path=None,
    game_name="",
    model=DEFAULT_MODEL,
    min_ocr_reads=2,
    two_digit_only=False,
    require_high_conf=False,
    bands_path=None,
    max_workers=6,
    vlm_caller=None,
):
    """Run VLM + RapidOCR agreement on still-unnamed team-A outfield pieces.

    Modifies D["drawn"] in place and returns a summary report dict.
    """
    t0 = time.perf_counter()
    drawn = D["drawn"] if isinstance(D, dict) and "drawn" in D else D
    valid_numbers, gk_numbers = _valid_outfield_numbers(root)
    rep = dict(
        enabled=True,
        model=model,
        min_ocr_reads=int(min_ocr_reads),
        two_digit_only=bool(two_digit_only),
        require_high_conf=bool(require_high_conf),
        gk_excluded=sorted(gk_numbers),
        pieces_considered=0,
        pieces_named=0,
        frames_named=0,
        api_calls=0,
        cache_hits=0,
        prompt_tokens=0,
        completion_tokens=0,
        est_cost_usd=0.0,
        elapsed_s=0.0,
        by_number={},
        named_pieces=[],
    )
    if not valid_numbers:
        return rep

    # Index boxes per frame and team-A outfield observations per track
    frame_boxes = defaultdict(list)
    box_by_ft = {}
    by_tid = defaultdict(list)
    allt = defaultdict(dict)
    used_names_at_frame = defaultdict(set)

    for (fi, tid), val in drawn.items():
        nm = _label(val)
        if nm is not None:
            used_names_at_frame[int(fi)].add(nm)

    for fr in T["frames"]:
        fi = int(fr["win_frame"])
        for t in fr["tracks"]:
            tid = int(t["track_id"])
            bb = t["bbox"]
            box_by_ft[(fi, tid)] = bb
            if not t.get("staff"):
                frame_boxes[fi].append((tid, bb, t.get("team"), bool(t.get("interpolated"))))
                allt[tid][fi] = ((bb[0] + bb[2]) / 2.0, bb[3])
            if t.get("team") == "A" and not t.get("staff"):
                by_tid[tid].append((fi, bb, bool(t.get("interpolated"))))

    scene = st.estimate_scene_motion(allt)

    def _is_overlapping(fi, tid, bb):
        for otid, obb, _otm, ointerp in frame_boxes.get(fi, ()):
            if otid == tid or ointerp:
                continue
            if _iou(bb, obb) >= rrp.CROSSING_IOU:
                return True
        return False

    kit_gate = _load_kit_gate(bands_path)
    rep["kit_gate_rejected"] = 0

    # Build candidate unnamed pieces
    candidates = []
    for tid in sorted(by_tid.keys()):
        obs = sorted(by_tid[tid], key=lambda x: x[0])
        # Extract unnamed spans (only frames with no drawn name)
        spans = []
        cur = []
        for fi, bb, interp in obs:
            if _label(drawn.get((fi, tid))) is None:
                cur.append((fi, bb, interp))
            else:
                if cur:
                    spans.append(cur)
                    cur = []
        if cur:
            spans.append(cur)

        tid_reads = raw_reads.get(tid, ())
        for sp in spans:
            real_sp = [(fi, bb) for fi, bb, interp in sp if not interp]
            if len(real_sp) < 5:
                continue
            frames = [fi for fi, _ in real_sp]
            feet = {fi: ((bb[0] + bb[2]) / 2.0, bb[3]) for fi, bb in real_sp}
            heights = {fi: (bb[3] - bb[1]) for fi, bb in real_sp}
            cuts = st.gap_cuts(frames, cap=st.GAP_CAP)
            cuts += st.jump_cuts(frames, feet, heights, scene, fps=st.FPS)
            # Clean non-overlapping valid reads for number_cuts
            clean_valid = []
            for fi, num, cf in tid_reads:
                if frames[0] <= fi <= frames[-1] and num in valid_numbers and cf >= st.CLEAN:
                    bb = box_by_ft.get((fi, tid))
                    if bb is not None and not _is_overlapping(fi, tid, bb):
                        clean_valid.append((fi, num))
            cuts += st.number_cuts(clean_valid)
            parts = st.apply_cuts(frames, cuts)

            for part_frames in parts:
                if len(part_frames) < 5:
                    continue
                f0, f1 = part_frames[0], part_frames[-1]
                if not _piece_passes_kit_gate(kit_gate, tid, f0, f1):
                    rep["kit_gate_rejected"] += 1
                    continue
                # Collect non-overlapping valid RapidOCR reads inside [f0, f1]
                piece_reads = []
                for fi, num, cf in tid_reads:
                    if f0 <= fi <= f1 and num in valid_numbers and cf >= st.VOTE_MIN:
                        bb = box_by_ft.get((fi, tid))
                        if bb is not None and not _is_overlapping(fi, tid, bb):
                            piece_reads.append((fi, num, cf))
                if not piece_reads:
                    continue
                ocr_counts = Counter(num for _, num, _ in piece_reads)
                # Filter by min_ocr_reads and two_digit_only before making any API call
                eligible = [
                    num for num, cnt in ocr_counts.items()
                    if cnt >= min_ocr_reads and (not two_digit_only or len(num) == 2)
                ]
                if not eligible:
                    continue
                clean_frames = [
                    fi for fi in part_frames
                    if not _is_overlapping(fi, tid, box_by_ft[(fi, tid)])
                ]
                if not clean_frames:
                    clean_frames = list(part_frames)
                read_fc = [(fi, cf) for fi, num, cf in piece_reads if num in eligible]
                sample_frames = _select_sample_frames(clean_frames, read_fc, max_frames=5)
                if not sample_frames:
                    continue
                mid_frame = clean_frames[len(clean_frames) // 2]
                cache_key = f"{PROMPT_VERSION}|{model}|{game_name}|t{tid}|{f0}-{f1}|{','.join(map(str, sample_frames))}"
                candidates.append(dict(
                    tid=tid, f0=f0, f1=f1, part_frames=part_frames,
                    sample_frames=sample_frames, mid_frame=mid_frame,
                    ocr_counts=ocr_counts, cache_key=cache_key,
                ))

    rep["pieces_considered"] = len(candidates)
    if not candidates:
        rep["elapsed_s"] = round(time.perf_counter() - t0, 3)
        return rep

    cache = _load_cache(cache_path)
    uncached = [c for c in candidates if c["cache_key"] not in cache]
    rep["cache_hits"] = len(candidates) - len(uncached)

    if uncached:
        needed_frames = set()
        for c in uncached:
            needed_frames.update(c["sample_frames"])
            needed_frames.add(c["mid_frame"])
        video_frames = _decode_video_frames(video_path, needed_frames) if vlm_caller is None else {}
        prompt_text = _prompt(valid_numbers)

        def _query_one(c):
            if vlm_caller is not None:
                return c["cache_key"], vlm_caller(c)
            jpg = _build_strip_jpeg(video_frames, box_by_ft, c["tid"], c["sample_frames"], c["mid_frame"])
            if jpg is None:
                return c["cache_key"], {"number": "NONE", "confidence": "low", "reason": "no_crop",
                                        "prompt_tokens": 0, "completion_tokens": 0}
            return c["cache_key"], _call_openai(jpg, prompt_text, model=model)

        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
            futs = [ex.submit(_query_one, c) for c in uncached]
            for fut in as_completed(futs):
                k, res = fut.result()
                cache[k] = res
                rep["api_calls"] += 1
                rep["prompt_tokens"] += int(res.get("prompt_tokens", 0))
                rep["completion_tokens"] += int(res.get("completion_tokens", 0))
        _save_cache(cache_path, cache)

    # Also compute total token/cost across all used entries (including cached) for reporting
    total_in = sum(int((cache.get(c["cache_key"]) or {}).get("prompt_tokens", 0)) for c in candidates)
    total_out = sum(int((cache.get(c["cache_key"]) or {}).get("completion_tokens", 0)) for c in candidates)
    rep["total_prompt_tokens"] = total_in
    rep["total_completion_tokens"] = total_out
    rep["est_cost_usd"] = round((total_in * COST_PER_1M_IN + total_out * COST_PER_1M_OUT) / 1e6, 5)
    rep["api_cost_this_run_usd"] = round(
        (rep["prompt_tokens"] * COST_PER_1M_IN + rep["completion_tokens"] * COST_PER_1M_OUT) / 1e6, 5
    )

    allowed_confs = ("high",) if require_high_conf else ("high", "medium")
    for c in candidates:
        res = cache.get(c["cache_key"]) or {}
        num = str(res.get("number", "NONE")).strip()
        conf = str(res.get("confidence", "low")).strip().lower()
        if num not in valid_numbers or conf not in allowed_confs:
            continue
        if two_digit_only and len(num) != 2:
            continue
        ocr_counts = c["ocr_counts"]
        n_votes = ocr_counts.get(num, 0)
        if n_votes < min_ocr_reads:
            continue
        # Reject if a rival valid number has strictly more RapidOCR reads on this piece
        max_rival = max((cnt for k, cnt in ocr_counts.items() if k != num), default=0)
        if max_rival > n_votes:
            continue
        # Apply to real frames of the piece, respecting once-per-frame
        applied = 0
        tid = c["tid"]
        for fi in c["part_frames"]:
            if _label(drawn.get((fi, tid))) is not None:
                continue
            if num in used_names_at_frame[fi]:
                continue
            drawn[(fi, tid)] = (num, "vlm_ocr_agree")
            used_names_at_frame[fi].add(num)
            applied += 1
        if applied > 0:
            rep["pieces_named"] += 1
            rep["frames_named"] += applied
            rep["by_number"][num] = rep["by_number"].get(num, 0) + applied
            rep["named_pieces"].append(dict(
                tid=tid, start=c["f0"], end=c["f1"], number=num,
                vlm_conf=conf, ocr_votes=n_votes, frames_named=applied,
            ))

    rep["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return rep
