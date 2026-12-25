"""Thin 3-frame (t-4, t, t+4) vision callers for claude-sonnet-5-6 and gpt-6.3-astra (v1.0).

Same request format, prompts, retry rules and JSON parsing as the hybrid triage runner.
API keys are read from the environment at call time and are never printed, logged or cached.
Successful answers are appended to a JSONL cache so an interrupted run never pays twice.

Optional dependency: requests (imported at module load; live API calls need it).
"""
import base64, hashlib, json, os, re, threading, time

import requests

from hybrid_triage_router import ASTRA, SONNET, call_cost, norm_task

PROVIDER = {SONNET: "anthropic", ASTRA: "openai"}
MAX_ATTEMPTS = 7

MOTION = ("Compare the three frames: a real field hockey ball (white or orange) usually moves relative to the "
          "turf and lines across frames, or is carried or struck near sticks and players, whereas static turf marks, "
          "line paint, cones or fixed field marks stay in the same spot on the pitch. ")
PROMPT_A = (
    "You are shown three 256x256 crops of the same fixed window from field hockey match footage: "
    "Frame t-4, Frame t (target), and Frame t+4 (4 video frames apart, about 0.13 s). "
    "A ball detector flagged a candidate object at the exact centre of the target crop. Decide whether the object "
    "at the exact centre of the target frame is a real field hockey ball (white or orange) or a false positive "
    "(shoe, stick, sock, line marker, glare, turf mark, etc.). " + MOTION +
    "Note that a shoe or stick also moves with its player, so motion alone does not make something a ball; "
    "camera panning can also shift static marks slightly between frames. "
    "Reply with strict JSON only, no other text: "
    '{"is_ball": true/false, "confidence": "high"|"medium"|"low", "moved_across_frames": true/false, "reason": "<short bucket>"}'
)
PROMPT_B = (
    "You are shown three 640x640 tiles of the same fixed window from field hockey match footage: "
    "Frame t-4, Frame t (target), and Frame t+4 (4 video frames apart, about 0.13 s). "
    "Decide whether a field hockey ball (white or orange) is visible anywhere in the target tile. " + MOTION +
    "Reply with strict JSON only, no other text: "
    '{"ball_visible": true/false, "confidence": "high"|"medium"|"low", '
    '"difficulty": "clear"|"shadow"|"blur"|"orange_ball"|"small_occluded"|"none", '
    '"approx_quadrant": "TL"|"TR"|"BL"|"BR"|"center"|"none", "moved_across_frames": true/false, "reason": "<short phrase>"}'
)
PROMPTS = {"task_a": PROMPT_A, "task_b": PROMPT_B}
LABELS = [("tm4", "Frame t-4:"), ("t", "Frame t (target):"), ("tp4", "Frame t+4:")]


def parse_json(text):
    """Strict-ish parse: the first JSON object in the reply. Returns (dict or None, error or None)."""
    m = re.search(r"\{.*\}", (text or "").strip(), re.S)
    if not m:
        return None, "no_json"
    try:
        obj = json.loads(m.group(0))
    except ValueError as ex:
        return None, f"json_error: {ex}"
    return (obj, None) if isinstance(obj, dict) else (None, "not_object")


def valid_answer(parsed, task):
    key = "is_ball" if norm_task(task) == "task_a" else "ball_visible"
    if not isinstance(parsed, dict) or not isinstance(parsed.get(key), bool):
        return False
    c = parsed.get("confidence")
    return isinstance(c, str) and c.strip().lower() in ("high", "medium", "low")


def build_request(model, task, panels):
    """panels: {"tm4": png bytes, "t": png bytes, "tp4": png bytes}. Returns (url, headers, body)."""
    task = norm_task(task)
    prompt = PROMPTS[task]
    b64 = {k: base64.b64encode(panels[k]).decode() for k, _ in LABELS}
    content = []
    if model == SONNET:
        for k, lab in LABELS:
            content += [{"type": "text", "text": lab},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64[k]}}]
        content.append({"type": "text", "text": prompt})
        body = {"model": model, "max_tokens": 3000, "messages": [{"role": "user", "content": content}]}
        headers = {"x-api-key": os.environ.get("ANTHROPIC_API_KEY", ""), "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        return "https://api.anthropic.com/v1/messages", headers, body
    if model == ASTRA:
        for k, lab in LABELS:
            content += [{"type": "text", "text": lab},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64[k]}}]
        content.append({"type": "text", "text": prompt})
        body = {"model": model, "messages": [{"role": "user", "content": content}], "max_completion_tokens": 16000}
        headers = {"Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", ""), "content-type": "application/json"}
        return "https://api.openai.com/v1/chat/completions", headers, body
    raise ValueError(f"unknown model {model!r}")


def extract(model, j):
    if model == SONNET:
        text = "".join(b.get("text", "") for b in j.get("content", []) if b.get("type") == "text")
        u = j.get("usage", {}) or {}
        return text, u.get("input_tokens"), u.get("output_tokens"), j.get("stop_reason")
    ch = (j.get("choices") or [{}])[0]
    text = (ch.get("message") or {}).get("content") or ""
    u = j.get("usage", {}) or {}
    return text, u.get("prompt_tokens"), u.get("completion_tokens"), ch.get("finish_reason")


def cache_key(model, task, panels):
    h = hashlib.sha256()
    h.update(f"{model}|{norm_task(task)}|3frame|".encode())
    for k, _ in LABELS:
        h.update(hashlib.sha256(panels[k]).digest())
    return h.hexdigest()


class JsonlCache:
    """Append-only JSONL cache of successful calls, keyed by model + task + panel hashes."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.data = {}
        if path and os.path.exists(path):
            with open(path) as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                        self.data[rec["key"]] = rec
                    except (ValueError, KeyError):
                        continue  # tolerate a torn last line after an interrupt

    def get(self, key):
        with self.lock:
            return self.data.get(key)

    def put(self, key, rec):
        if not self.path:
            return
        with self.lock:
            self.data[key] = rec
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "a") as fh:
                fh.write(json.dumps(dict(rec, key=key)) + "\n")
                fh.flush()


class Budget:
    """Thread-safe spend tracker for the --max-usd guard."""

    def __init__(self, max_usd=None):
        self.max_usd = max_usd
        self.spent = 0.0
        self.reserved = 0.0
        self.lock = threading.Lock()

    def reserve(self, est):
        """Reserve an estimated call cost; False if it would exceed the budget."""
        with self.lock:
            if self.max_usd is not None and self.spent + self.reserved + est > self.max_usd + 1e-12:
                return False
            self.reserved += est
            return True

    def settle(self, est, actual):
        with self.lock:
            self.reserved -= est
            self.spent += actual


_local = threading.local()


def _session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def call_model(model, task, panels, cache=None, budget=None, post=None, sleep=time.sleep):
    """Call one model on one item. Returns a record dict; never raises for API failures.

    record: parsed, answer fields, tokens, cost_usd, latency_s, attempts, retries, cached, error/parse_error.
    """
    task = norm_task(task)
    key = cache_key(model, task, panels)
    if cache is not None:
        hit = cache.get(key)
        if hit is not None:
            return dict(hit, cached=True, cost_usd=0.0, paid_cost_usd=hit.get("cost_usd", 0.0))
    est = 0.0
    if budget is not None:
        from hybrid_triage_router import MEAN_CALL_USD
        est = MEAN_CALL_USD[task][model] * 1.5  # conservative per-call reservation
        if not budget.reserve(est):
            return {"model": model, "task": task, "skipped": "max_usd", "parsed": None, "cost_usd": 0.0, "cached": False}
    post = post or (lambda url, headers, body: _session().post(url, headers=headers, json=body, timeout=300))
    url, headers, body = build_request(model, task, panels)
    attempts = http_retries = parse_retries = 0
    billed = 0.0
    result = None
    while True:
        attempts += 1
        t0 = time.perf_counter()
        try:
            r = post(url, headers, body)
            lat = round(time.perf_counter() - t0, 3)
            if (r.status_code == 429 or r.status_code >= 500) and attempts < MAX_ATTEMPTS:
                http_retries += 1
                ra = r.headers.get("retry-after") if hasattr(r, "headers") else None
                try:
                    sleep(float(ra) if ra else min(2 ** attempts, 30))
                except ValueError:
                    sleep(min(2 ** attempts, 30))
                continue
            if r.status_code != 200:
                result = {"error": f"http {r.status_code}", "parsed": None, "latency_s": lat}
                break
            text, tin, tout, finish = extract(model, r.json())
            billed += call_cost(model, tin, tout)
            parsed, perr = parse_json(text)
            if parsed is not None and not valid_answer(parsed, task):
                parsed, perr = None, "schema_error"
            if parsed is None and parse_retries < 1 and attempts < MAX_ATTEMPTS:
                parse_retries += 1
                continue
            result = {"raw_text": text, "parsed": parsed, "parse_error": perr, "latency_s": lat,
                      "input_tokens": tin, "output_tokens": tout, "finish": finish}
            break
        except (requests.RequestException, ValueError) as ex:
            if attempts < MAX_ATTEMPTS:
                http_retries += 1
                sleep(min(2 ** attempts, 30))
                continue
            result = {"error": f"exception: {type(ex).__name__}", "parsed": None}
            break
    result.update(model=model, task=task, attempts=attempts, http_retries=http_retries, parse_retries=parse_retries,
                  cost_usd=round(billed, 8), cached=False)
    if budget is not None:
        budget.settle(est, billed)
    if cache is not None and result.get("parsed") is not None:
        cache.put(key, {k: v for k, v in result.items() if k != "cached"})
    return result
