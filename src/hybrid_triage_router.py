"""Hybrid vision-triage routing and 3-tier queue ordering (v1.0).

Pure and deterministic: no I/O, no network. Every item is kept; routing only decides
which tier it lands in and in which order the queue is reviewed.

Tiers: 1 = likely ball, review first; 2 = uncertain; 3 = likely empty / false positive,
quick skim last. Nothing is ever deleted.

Default split: Task B (hard-miss tiles) uses GPT-6.3 Astra only; Task A (candidate
crops) uses Claude Sonnet 5.6 only. 0% of items are auto-deleted.

A model answer is a dict with "positive" (bool or None) and "confidence"
("high" | "medium" | "low" | None). None means the model was not called or failed.
"""
import math

SONNET = "claude-sonnet-5-6"
ASTRA = "gpt-6.3-astra"
PRICES = {  # USD per million tokens
    SONNET: {"input": 2.0, "output": 10.0},
    ASTRA: {"input": 8.0, "output": 40.0},
}
# Mean USD per call measured on the 150-item validation set.
MEAN_CALL_USD = {
    "task_a": {SONNET: 0.003740, ASTRA: 0.006417},
    "task_b": {SONNET: 0.006208, ASTRA: 0.016478},
}
TASKS = ("task_a", "task_b")

# rule -> (first model, escalation predicate on the first model's answer or None)
# Escalation predicates decide whether the second model is called.
RULES = {
    "pure_sonnet": (SONNET, None),
    "pure_astra": (ASTRA, None),
    # B1: accept Sonnet "ball" at any confidence; escalate Sonnet negatives (and failures).
    "sonnet_pos_else_astra": (SONNET, lambda a: a["positive"] is not True),
    # B2: accept Sonnet only when it is high confidence (positive or negative).
    "sonnet_high_else_astra": (SONNET, lambda a: a["confidence"] != "high" or a["positive"] is None),
    # B3: accept only Sonnet high-confidence positives.
    "sonnet_high_pos_else_astra": (SONNET, lambda a: not (a["positive"] is True and a["confidence"] == "high")),
    # Task A: Sonnet high-confidence negatives go to the back (kept); everything else goes to Astra.
    "sonnet_high_neg_back_else_astra": (SONNET, lambda a: not (a["positive"] is False and a["confidence"] == "high")),
}
# Winners of the offline 150-item simulation.
DEFAULT_RULE = {"task_b": "pure_astra", "task_a": "pure_sonnet"}


def norm_task(task):
    t = str(task).lower().replace("-", "_")
    t = {"a": "task_a", "b": "task_b"}.get(t, t)
    if t not in TASKS:
        raise ValueError(f"unknown task {task!r}; use task_a or task_b")
    return t


def answer_from_parsed(parsed, task):
    """Convert a saved/parsed model JSON object into an answer dict."""
    if not isinstance(parsed, dict):
        return {"positive": None, "confidence": None}
    key = "is_ball" if norm_task(task) == "task_a" else "ball_visible"
    v = parsed.get(key)
    if isinstance(v, str):
        v = {"true": True, "false": False}.get(v.strip().lower())
    if not isinstance(v, bool):
        v = None
    c = parsed.get("confidence")
    c = c.strip().lower() if isinstance(c, str) else None
    return {"positive": v, "confidence": c if c in ("high", "medium", "low") else None}


def tier_for(ans):
    """Tier 1: positive. Tier 3: negative with high confidence. Tier 2: everything else."""
    if ans is None or ans.get("positive") is None:
        return 2
    if ans["positive"]:
        return 1
    return 3 if ans.get("confidence") == "high" else 2


def escalates(rule, first_answer):
    first, pred = RULES[rule]
    if pred is None:
        return False
    return bool(pred(first_answer or {"positive": None, "confidence": None}))


def models_for(rule):
    first, pred = RULES[rule]
    second = ASTRA if first == SONNET else SONNET
    return (first,) if pred is None else (first, second)


def route(task, rule, sonnet=None, astra=None):
    """Decide the tier for one item.

    sonnet / astra: answer dicts (or None if not called). Returns a dict with
    tier, positive (final binary decision), decided_by, escalated.
    """
    norm_task(task)
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; choose from {sorted(RULES)}")
    first, _ = RULES[rule]
    ans = {SONNET: sonnet, ASTRA: astra}
    fa = ans[first]
    if not escalates(rule, fa):
        final, by, esc = fa, first, False
    else:
        second = ASTRA if first == SONNET else SONNET
        sa = ans[second]
        esc = True
        if sa is not None and sa.get("positive") is not None:
            final, by = sa, second
        else:
            final, by = fa, first  # second model failed: fall back to the first answer
    final = final or {"positive": None, "confidence": None}
    return {"tier": tier_for(final), "positive": final.get("positive"), "confidence": final.get("confidence"),
            "decided_by": by, "escalated": esc}


def order_queue(items):
    """Stable sort by tier. items: dicts with "tier" (and optional "index"). Returns a new list
    containing every input item exactly once, with "rank" (1-based) added."""
    idx = sorted(range(len(items)), key=lambda i: (items[i]["tier"], items[i].get("index", i)))
    out = []
    for rank, i in enumerate(idx, 1):
        d = dict(items[i])
        d["rank"] = rank
        out.append(d)
    assert len(out) == len(items)
    return out


def call_cost(model, input_tokens, output_tokens):
    p = PRICES[model]
    return ((input_tokens or 0) * p["input"] + (output_tokens or 0) * p["output"]) / 1e6


def estimate_usd(task, rule, n_items, escalation_rate=None):
    """Pre-run cost estimate. Without a known escalation rate, assume every item escalates (upper bound)."""
    task = norm_task(task)
    ms = models_for(rule)
    est = n_items * MEAN_CALL_USD[task][ms[0]]
    if len(ms) > 1:
        rate = 1.0 if escalation_rate is None else escalation_rate
        est += n_items * rate * MEAN_CALL_USD[task][ms[1]]
    return est


def percentile(values, q):
    """Linear-interpolation percentile, same definition as numpy's default."""
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def score_queue(rows):
    """rows: dicts with gt (bool), positive (bool or None), tier, cost, latency, in queue order index.
    Returns binary metrics, tier composition, queue-front hit counts and cost/latency."""
    n = len(rows)
    tp = sum(1 for r in rows if r["gt"] and r["positive"] is True)
    fp = sum(1 for r in rows if not r["gt"] and r["positive"] is True)
    fn = sum(1 for r in rows if r["gt"] and r["positive"] is not True)
    tn = n - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    srt = order_queue([dict(r, index=i) for i, r in enumerate(rows)])
    tiers = {t: [r for r in rows if r["tier"] == t] for t in (1, 2, 3)}
    cost = sum(r.get("cost", 0.0) for r in rows)
    lat = [r.get("latency") for r in rows if r.get("latency") is not None]
    out = {
        "n": n, "positives": tp + fn, "negatives": tn + fp, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
        "tiers": {str(t): {"items": len(v), "real_balls": sum(1 for r in v if r["gt"])} for t, v in tiers.items()},
        "tier1_precision": round(sum(1 for r in tiers[1] if r["gt"]) / len(tiers[1]), 4) if tiers[1] else None,
        "tier3_real_balls": sum(1 for r in tiers[3] if r["gt"]),
        "items_kept": len(srt),
        "escalated": sum(1 for r in rows if r.get("escalated")),
        "cost_usd": round(cost, 6), "cost_per_100": round(cost / n * 100, 4) if n else None,
        "latency_p50_s": round(percentile(lat, 50), 3) if lat else None,
        "latency_p95_s": round(percentile(lat, 95), 3) if lat else None,
        "queue_ids": [r["id"] for r in srt],
    }
    for k in (35, 40):
        if n >= k:
            out[f"front{k}_real_balls"] = sum(1 for r in srt[:k] if r["gt"])
    return out
