"""Tests for the hybrid vision-triage queue sorter (v1.0). No live API calls."""
import hashlib
import itertools
import json
import os
import sys

import cv2
import numpy as np
import pytest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import hybrid_triage_clients as clients  # noqa: E402
import hybrid_triage_router as router  # noqa: E402
import hybrid_triage_sort as sort_pack  # noqa: E402
from hybrid_triage_router import ASTRA, SONNET  # noqa: E402

ANSWERS = [None] + [{"positive": p, "confidence": c} for p in (True, False, None) for c in ("high", "medium", "low", None)]


def panels(tag=b"x"):
    return {"tm4": b"\x89PNG-tm4-" + tag, "t": b"\x89PNG-t-" + tag, "tp4": b"\x89PNG-tp4-" + tag}


def A(p, c):
    return {"positive": p, "confidence": c}


def write_synthetic_video(path, n_frames=20, size=(800, 600)):
    w, h = size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))
    assert vw.isOpened()
    for i in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (20, 80 + (i * 7) % 80, 20)
        cv2.circle(frame, (80 + i * 12, 120 + (i % 5) * 8), 10, (240, 240, 240), -1)
        vw.write(frame)
    vw.release()


def write_synthetic_pack(pack_dir, n_items=6, start_frame=6):
    os.makedirs(pack_dir, exist_ok=True)
    frames_dir = os.path.join(pack_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    man_frames, pre_frames = [], []
    for i in range(n_items):
        frame_idx = start_frame + i
        name = f"frames/item_{i:02d}.jpg"
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        img[:, :] = (30, 90, 30)
        cv2.circle(img, (200 + i * 20, 180), 12, (250, 250, 250), -1)
        cv2.imwrite(os.path.join(pack_dir, name), img)
        hint = [220.0 + i * 15, 190.0]
        man_frames.append({"id": f"item_{i:02d}", "file": name, "frame": frame_idx, "hint_xy": hint})
        pre_frames.append({"file": name, "clip_frame": frame_idx, "k": i, "hint_xy": hint})
    manifest = {"pack_id": "synthetic_pack", "frames": man_frames}
    prefill = {"prefill_id": "synthetic_prefill", "frames": pre_frames}
    with open(os.path.join(pack_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh)
    with open(os.path.join(pack_dir, "prefill.json"), "w") as fh:
        json.dump(prefill, fh)
    return manifest, prefill


# ---------------------------------------------------------------- routing / tiering
@pytest.mark.parametrize("task", ["task_a", "task_b"])
@pytest.mark.parametrize("rule", sorted(router.RULES))
def test_every_combination_routes_to_valid_tier_and_nothing_dropped(task, rule):
    items = []
    for i, (s, a) in enumerate(itertools.product(ANSWERS, ANSWERS)):
        d = router.route(task, rule, s, a)
        assert d["tier"] in (1, 2, 3)
        items.append({"id": i, "tier": d["tier"]})
    q = router.order_queue(items)
    assert len(q) == len(items)
    assert sorted(x["id"] for x in q) == list(range(len(items)))
    assert [x["tier"] for x in q] == sorted(x["tier"] for x in q)
    assert [x["rank"] for x in q] == list(range(1, len(items) + 1))


def test_default_rules_split_by_task():
    assert router.DEFAULT_RULE["task_b"] == "pure_astra"
    assert router.DEFAULT_RULE["task_a"] == "pure_sonnet"
    assert router.models_for(router.DEFAULT_RULE["task_b"]) == (ASTRA,)
    assert router.models_for(router.DEFAULT_RULE["task_a"]) == (SONNET,)


def test_tier_definition():
    assert router.tier_for(A(True, "low")) == 1
    assert router.tier_for(A(False, "high")) == 3
    assert router.tier_for(A(False, "medium")) == 2
    assert router.tier_for(A(False, "low")) == 2
    assert router.tier_for(None) == 2
    assert router.tier_for(A(None, "high")) == 2


def test_b1_sonnet_pos_else_astra():
    r = "sonnet_pos_else_astra"
    assert router.route("task_b", r, A(True, "low"), None) == {
        "tier": 1, "positive": True, "confidence": "low", "decided_by": SONNET, "escalated": False}
    d = router.route("task_b", r, A(False, "medium"), A(True, "high"))
    assert (d["tier"], d["decided_by"], d["escalated"]) == (1, ASTRA, True)
    d = router.route("task_b", r, A(False, "medium"), A(False, "high"))
    assert d["tier"] == 3
    d = router.route("task_b", r, A(False, "low"), A(False, "medium"))
    assert d["tier"] == 2


def test_b2_and_b3():
    d = router.route("task_b", "sonnet_high_else_astra", A(False, "high"), A(True, "high"))
    assert (d["tier"], d["escalated"], d["decided_by"]) == (3, False, SONNET)
    d = router.route("task_b", "sonnet_high_else_astra", A(True, "medium"), A(False, "high"))
    assert (d["tier"], d["escalated"], d["decided_by"]) == (3, True, ASTRA)
    d = router.route("task_b", "sonnet_high_pos_else_astra", A(True, "medium"), A(True, "medium"))
    assert (d["escalated"], d["tier"]) == (True, 1)
    d = router.route("task_b", "sonnet_high_pos_else_astra", A(False, "high"), A(True, "high"))
    assert (d["escalated"], d["tier"], d["decided_by"]) == (True, 1, ASTRA)
    d = router.route("task_b", "sonnet_high_pos_else_astra", A(True, "high"), None)
    assert (d["escalated"], d["tier"]) == (False, 1)


def test_task_a_sonnet_high_neg_back_else_astra():
    r = "sonnet_high_neg_back_else_astra"
    d = router.route("task_a", r, A(False, "high"), None)
    assert (d["tier"], d["escalated"]) == (3, False)
    d = router.route("task_a", r, A(True, "high"), A(False, "medium"))
    assert (d["tier"], d["escalated"], d["decided_by"]) == (2, True, ASTRA)


def test_second_model_failure_falls_back_and_missing_answers_go_to_tier2():
    d = router.route("task_b", "sonnet_pos_else_astra", A(False, "medium"), None)
    assert (d["tier"], d["decided_by"]) == (2, SONNET)
    d = router.route("task_b", "pure_astra", None, None)
    assert d["tier"] == 2
    d = router.route("task_b", "sonnet_pos_else_astra", None, None)
    assert d["tier"] == 2


def test_answer_parsing():
    assert router.answer_from_parsed({"ball_visible": True, "confidence": "High"}, "task_b") == {
        "positive": True, "confidence": "high"}
    assert router.answer_from_parsed({"is_ball": False, "confidence": "medium"}, "task_a") == {
        "positive": False, "confidence": "medium"}
    assert router.answer_from_parsed({"ball_visible": "yes"}, "B")["positive"] is None
    assert router.answer_from_parsed(None, "task_b") == {"positive": None, "confidence": None}


def test_order_is_stable_within_tier():
    items = [{"id": c, "tier": t} for c, t in zip("abcdef", [2, 1, 3, 1, 2, 3])]
    assert [x["id"] for x in router.order_queue(items)] == list("bdaecf")


def test_cost_estimation():
    assert router.call_cost(SONNET, 1_000_000, 0) == 2.0
    assert router.call_cost(ASTRA, 0, 1_000_000) == 40.0
    assert router.models_for("pure_astra") == (ASTRA,)
    assert router.models_for("sonnet_pos_else_astra") == (SONNET, ASTRA)
    up = router.estimate_usd("task_b", "sonnet_pos_else_astra", 100)
    assert up == pytest.approx(0.6208 + 1.6478, abs=1e-3)
    assert router.estimate_usd("task_b", "pure_astra", 100) == pytest.approx(1.6478, abs=1e-3)


def test_score_queue_keeps_every_item_and_reports_metrics():
    rows = [
        {"id": "a", "gt": True, "positive": True, "tier": 1, "cost": 0.01, "latency": 1.0},
        {"id": "b", "gt": False, "positive": False, "tier": 3, "cost": 0.01, "latency": 1.2},
        {"id": "c", "gt": True, "positive": False, "tier": 3, "cost": 0.01, "latency": 0.8},
        {"id": "d", "gt": False, "positive": True, "tier": 1, "cost": 0.01, "latency": 1.1},
        {"id": "e", "gt": True, "positive": None, "tier": 2, "cost": 0.00, "latency": None},
    ]
    out = router.score_queue(rows)
    assert out["n"] == 5
    assert out["items_kept"] == 5
    assert out["tp"] == 1 and out["fp"] == 1 and out["fn"] == 2 and out["tn"] == 1
    assert out["tier3_real_balls"] == 1
    assert out["queue_ids"][:2] == ["a", "d"]
    assert out["cost_usd"] == pytest.approx(0.04)


# ---------------------------------------------------------------- API clients (mocked)
class Resp:
    def __init__(self, status, body=None, headers=None):
        self.status_code = status
        self._body = body or {}
        self.headers = headers or {}

    def json(self):
        return self._body


def anthropic_body(text, tin=700, tout=150):
    return {"content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": text}],
            "usage": {"input_tokens": tin, "output_tokens": tout}, "stop_reason": "end_turn"}


def openai_body(text, tin=1700, tout=60):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": tin, "completion_tokens": tout}}


def seq_post(responses, seen):
    it = iter(responses)

    def post(url, headers, body):
        seen.append((url, body))
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r
    return post


NOSLEEP = lambda s: None  # noqa: E731


def test_payload_matches_prompt_format_and_three_image_blocks():
    assert "is_ball" in clients.PROMPTS["task_a"]
    assert "ball_visible" in clients.PROMPTS["task_b"]
    url, headers, body = clients.build_request(SONNET, "task_b", panels())
    assert url == "https://api.anthropic.com/v1/messages"
    c = body["messages"][0]["content"]
    assert [x.get("text") for x in c if x["type"] == "text"][:3] == ["Frame t-4:", "Frame t (target):", "Frame t+4:"]
    assert sum(1 for x in c if x["type"] == "image") == 3 and body["max_tokens"] == 3000
    url, headers, body = clients.build_request(ASTRA, "task_a", panels())
    assert url == "https://api.openai.com/v1/chat/completions"
    c = body["messages"][0]["content"]
    assert sum(1 for x in c if x["type"] == "image_url") == 3 and c[-1]["text"] == clients.PROMPTS["task_a"]


def test_parser_on_synthetic_model_replies():
    parsed, err = clients.parse_json('prefix {"is_ball": true, "confidence": "high", "reason": "moved"} suffix')
    assert err is None and parsed["is_ball"] is True
    assert clients.valid_answer(parsed, "task_a")
    parsed, err = clients.parse_json('{"ball_visible": false, "confidence": "medium"}')
    assert err is None and clients.valid_answer(parsed, "task_b")
    assert clients.parse_json("no json here")[0] is None
    assert clients.parse_json('{"is_ball": tru}')[0] is None
    assert not clients.valid_answer({"ball_visible": "true", "confidence": "high"}, "task_b")
    text, tin, tout, finish = clients.extract(SONNET, anthropic_body('{"is_ball": false, "confidence": "low"}', 11, 7))
    assert '"is_ball": false' in text and (tin, tout, finish) == (11, 7, "end_turn")
    text, tin, tout, finish = clients.extract(ASTRA, openai_body('{"ball_visible": true, "confidence": "high"}', 21, 9))
    assert '"ball_visible": true' in text and (tin, tout, finish) == (21, 9, "stop")


def test_mocked_success_cost_and_cache(tmp_path):
    cache = clients.JsonlCache(str(tmp_path / "c.jsonl"))
    seen = []
    post = seq_post([Resp(200, anthropic_body('{"is_ball": false, "confidence": "high"}', 703, 168))], seen)
    r = clients.call_model(SONNET, "task_a", panels(), cache, None, post=post, sleep=NOSLEEP)
    assert r["parsed"]["is_ball"] is False and not r["cached"]
    assert r["cost_usd"] == pytest.approx((703 * 2 + 168 * 10) / 1e6)
    r2 = clients.call_model(SONNET, "task_a", panels(), clients.JsonlCache(str(tmp_path / "c.jsonl")), None,
                            post=seq_post([], seen), sleep=NOSLEEP)
    assert r2["cached"] and r2["cost_usd"] == 0.0 and len(seen) == 1
    assert clients.cache_key(SONNET, "task_a", panels()) != clients.cache_key(SONNET, "task_b", panels())
    assert clients.cache_key(SONNET, "task_a", panels()) != clients.cache_key(ASTRA, "task_a", panels())


def test_retries_on_429_500_and_parse_failure():
    seen = []
    post = seq_post([Resp(429, headers={"retry-after": "0"}), Resp(503),
                     Resp(200, openai_body("I think it is a ball")),
                     Resp(200, openai_body('{"ball_visible": true, "confidence": "medium"}', 1683, 75))], seen)
    r = clients.call_model(ASTRA, "task_b", panels(), None, None, post=post, sleep=NOSLEEP)
    assert r["parsed"]["ball_visible"] is True
    assert r["http_retries"] == 2 and r["parse_retries"] == 1 and r["attempts"] == 4
    assert r["cost_usd"] == pytest.approx(((1700 + 1683) * 8 + (60 + 75) * 40) / 1e6)


def test_errors_are_reported_not_raised_and_not_cached(tmp_path):
    cache = clients.JsonlCache(str(tmp_path / "c.jsonl"))
    r = clients.call_model(SONNET, "task_b", panels(), cache, None, post=seq_post([Resp(401)], []), sleep=NOSLEEP)
    assert r["error"] == "http 401" and r["parsed"] is None
    r = clients.call_model(SONNET, "task_b", panels(b"y"), cache, None,
                           post=seq_post([Resp(200, anthropic_body("nope")), Resp(200, anthropic_body("still nope"))], []),
                           sleep=NOSLEEP)
    assert r["parsed"] is None and r["parse_error"]
    assert cache.data == {}


def test_cache_tolerates_torn_last_line(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps({"key": "k1", "parsed": {"is_ball": True}}) + "\n" + '{"key": "k2", "par')
    c = clients.JsonlCache(str(p))
    assert list(c.data) == ["k1"]


# ---------------------------------------------------------------- cost guard
def test_budget_reserve_and_settle():
    b = clients.Budget(0.02)
    assert b.reserve(0.015)
    b.settle(0.015, 0.010)
    assert not b.reserve(0.015)
    assert b.reserve(0.010)
    assert clients.Budget(None).reserve(1e9)


def test_call_skipped_when_budget_exhausted():
    b = clients.Budget(0.0)
    r = clients.call_model(ASTRA, "task_b", panels(), None, b, post=seq_post([], []), sleep=NOSLEEP)
    assert r["skipped"] == "max_usd" and r["cost_usd"] == 0.0


def fake_caller_factory(answers, calls):
    """answers: {(model, item_tag): parsed}. Panels carry the tag in their bytes."""
    def caller(model, task, pans, cache=None, budget=None):
        tag = pans["t"].split(b"|")[1]
        if cache is not None:
            hit = cache.get(clients.cache_key(model, task, pans))
            if hit:
                calls.append(("cached", model, tag))
                return dict(hit, cached=True, cost_usd=0.0)
        if budget is not None and not budget.reserve(0.001):
            return {"model": model, "skipped": "max_usd", "parsed": None, "cost_usd": 0.0, "cached": False}
        calls.append(("api", model, tag))
        parsed = answers.get((model, tag))
        rec = {"model": model, "parsed": parsed, "cost_usd": 0.001, "latency_s": 1.0, "cached": False}
        if budget is not None:
            budget.settle(0.001, 0.001)
        if cache is not None and parsed is not None:
            cache.put(clients.cache_key(model, task, pans), rec)
        return rec
    return caller


def test_cascade_only_escalates_where_rule_says_and_budget_keeps_all_items():
    items = [{"id": t, "index": i} for i, t in enumerate([b"p", b"n", b"m"])]
    pans = {it["id"]: {"t": b"x|" + it["id"], "tm4": b"", "tp4": b""} for it in items}
    answers = {(SONNET, b"p"): {"ball_visible": True, "confidence": "low"},
               (SONNET, b"n"): {"ball_visible": False, "confidence": "medium"},
               (SONNET, b"m"): {"ball_visible": False, "confidence": "high"},
               (ASTRA, b"n"): {"ball_visible": True, "confidence": "high"},
               (ASTRA, b"m"): {"ball_visible": False, "confidence": "high"}}
    calls = []
    first, second, r1, r2 = sort_pack.run_cascade("task_b", "sonnet_pos_else_astra", items, pans, None, None, 2,
                                                  caller=fake_caller_factory(answers, calls))
    assert first == SONNET and second == ASTRA
    assert set(r2) == {b"n", b"m"}
    calls = []
    budget = clients.Budget(0.002)
    first, second, r1, r2 = sort_pack.run_cascade("task_b", "sonnet_pos_else_astra", items, pans, None, budget, 1,
                                                  caller=fake_caller_factory(answers, calls))
    assert sum(1 for c in calls if c[0] == "api") == 2
    for it in items:
        s = router.answer_from_parsed(r1[it["id"]].get("parsed"), "task_b")
        a = router.answer_from_parsed((r2.get(it["id"]) or {}).get("parsed"), "task_b")
        assert router.route("task_b", "sonnet_pos_else_astra", s, a)["tier"] in (1, 2, 3)


def test_resume_cache_avoids_double_pay(tmp_path):
    items = [{"id": t, "index": i} for i, t in enumerate([b"p", b"n"])]
    pans = {it["id"]: {"t": b"x|" + it["id"], "tm4": b"", "tp4": b""} for it in items}
    answers = {(ASTRA, b"p"): {"ball_visible": True, "confidence": "high"},
               (ASTRA, b"n"): {"ball_visible": False, "confidence": "high"}}
    cache = clients.JsonlCache(str(tmp_path / "cache.jsonl"))
    calls = []
    sort_pack.run_cascade("task_b", "pure_astra", items, pans, cache, None, 1, caller=fake_caller_factory(answers, calls))
    assert [c[0] for c in calls] == ["api", "api"]
    calls.clear()
    cache2 = clients.JsonlCache(str(tmp_path / "cache.jsonl"))
    sort_pack.run_cascade("task_b", "pure_astra", items[:1], pans, cache2, None, 1, caller=fake_caller_factory(answers, calls))
    assert [c[0] for c in calls] == ["cached"]


# ---------------------------------------------------------------- CLI on a synthetic pack (dry run, no API)
@pytest.fixture
def synthetic_pack(tmp_path):
    pack = tmp_path / "pack"
    video = tmp_path / "clip.mp4"
    write_synthetic_video(video)
    write_synthetic_pack(str(pack))
    return pack, video


def test_cli_dry_run_builds_panels_without_api(synthetic_pack, monkeypatch):
    pack, video = synthetic_pack

    def boom(*a, **k):
        raise AssertionError("API call attempted during dry run")
    monkeypatch.setattr(clients, "call_model", boom)
    out = pack.parent / "out"
    rc = sort_pack.main([str(pack), "--video", str(video), "--task", "task_b", "--dry-run",
                         "--max-usd", "2", "--out-dir", str(out)])
    assert rc == 0
    rep = json.load(open(out / "triage_report.json"))
    assert rep["dry_run"] and rep["items"] == 6 and rep["rule"] == "pure_astra"
    assert len(os.listdir(out / "triage_panels")) == 18
    assert not (out / "manifest_sorted.json").exists()
    assert not (pack / "triage_report.json").exists()


def test_cli_live_requires_max_usd(synthetic_pack):
    pack, video = synthetic_pack
    with pytest.raises(SystemExit):
        sort_pack.main([str(pack), "--video", str(video), "--out-dir", str(pack.parent / "o2")])


def test_cli_originals_are_never_modified(synthetic_pack):
    pack, video = synthetic_pack
    before = {f: open(pack / f, "rb").read() for f in ("manifest.json", "prefill.json")}
    out = pack.parent / "dry"
    rc = sort_pack.main([str(pack), "--video", str(video), "--task", "task_a", "--dry-run", "--out-dir", str(out)])
    assert rc == 0
    for k, v in before.items():
        assert open(pack / k, "rb").read() == v


def test_sorted_outputs_keep_every_frame_and_originals(synthetic_pack, tmp_path):
    pack, _video = synthetic_pack
    pack_dir, man, pre, items = sort_pack.load_pack(str(pack))
    assert len(items) == 6 and all(it["hint_xy"] for it in items)
    before = {f: open(pack / f, "rb").read() for f in ("manifest.json", "prefill.json")}
    tiers = [1, 2, 3]
    decisions = {it["id"]: {"tier": tiers[it["index"] % 3], "rule": "pure_astra"} for it in items}
    out = tmp_path / "sorted"
    out.mkdir()
    order, written = sort_pack.write_sorted(str(out), man, pre, items, decisions)
    assert len(order) == 6 and len(written) == 2
    ms = json.load(open(out / "manifest_sorted.json"))
    ps = json.load(open(out / "prefill_sorted.json"))
    assert sorted(f["file"] for f in ms["frames"]) == sorted(f["file"] for f in man["frames"])
    assert [f["file"] for f in ms["frames"]] == [f["file"] for f in ps["frames"]]
    assert [f["triage"]["tier"] for f in ps["frames"]] == sorted(f["triage"]["tier"] for f in ps["frames"])
    assert [f["k"] for f in ps["frames"]] == list(range(6))
    assert [f["clip_frame"] for f in ps["frames"]] == [f["frame"] for f in ms["frames"]]
    for k, v in before.items():
        assert open(pack / k, "rb").read() == v


def test_panels_are_native_resolution_and_deterministic(synthetic_pack, tmp_path):
    pack, video = synthetic_pack
    pack_dir, man, pre, items = sort_pack.load_pack(str(pack))
    out_a = sort_pack.build_panels("task_a", items, pack_dir, str(video), str(tmp_path / "a"))
    out_b = sort_pack.build_panels("task_b", items, pack_dir, str(video), str(tmp_path / "b"))
    for it in items:
        for k in ("tm4", "t", "tp4"):
            im_a = cv2.imdecode(np.frombuffer(out_a[it["id"]][k], np.uint8), cv2.IMREAD_COLOR)
            im_b = cv2.imdecode(np.frombuffer(out_b[it["id"]][k], np.uint8), cv2.IMREAD_COLOR)
            assert im_a.shape[:2] == (256, 256)
            assert im_b.shape[:2] == (640, 640)
        assert hashlib.sha256(out_a[it["id"]]["t"]).hexdigest() != hashlib.sha256(out_a[it["id"]]["tm4"]).hexdigest()
    out_a2 = sort_pack.build_panels("task_a", items, pack_dir, str(video), str(tmp_path / "a2"))
    for it in items:
        for k in ("tm4", "t", "tp4"):
            assert hashlib.sha256(out_a[it["id"]][k]).hexdigest() == hashlib.sha256(out_a2[it["id"]][k]).hexdigest()


def test_task_a_dry_run_uses_pure_sonnet(synthetic_pack):
    pack, video = synthetic_pack
    out = pack.parent / "task_a_out"
    rc = sort_pack.main([str(pack), "--video", str(video), "--task", "task_a", "--dry-run", "--out-dir", str(out)])
    assert rc == 0
    rep = json.load(open(out / "triage_report.json"))
    assert rep["rule"] == "pure_sonnet" and rep["models"] == [SONNET]
