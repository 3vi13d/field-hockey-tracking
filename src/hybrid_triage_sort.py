#!/usr/bin/env python3
"""Hybrid vision-triage queue sorter for field hockey labelling packs (v1.0).

Reads a pack directory (manifest.json + prefill.json, the format the labelling UI serves),
builds 3-frame panels (t-4, t, t+4) per frame, runs the hybrid cascade, and writes a
NON-DESTRUCTIVE sorted copy:
  manifest_sorted.json   manifest.json with frames reordered Tier 1, Tier 2, Tier 3
  prefill_sorted.json    prefill.json reordered the same way (the labelling UI reads prefill.json
                         and walks frames in array order; labels are keyed by clip_frame)
  triage_report.json     per-item tiers, model answers, calls, cost
Original pack files are never modified and no frame is ever removed.

Default routing: Task B uses GPT-6.3 Astra; Task A uses Claude Sonnet 5.6. 0% auto-deleted.

Examples:
  python src/hybrid_triage_sort.py /path/to/pack --video clip.mp4 --task task_b --dry-run --max-usd 1.00
  python src/hybrid_triage_sort.py /path/to/pack --video clip.mp4 --task task_b --max-usd 1.00 --concurrency 6
"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hybrid_triage_clients as clients  # noqa: E402
from hybrid_triage_router import (ASTRA, DEFAULT_RULE, RULES, SONNET, answer_from_parsed, escalates,  # noqa: E402
                                  estimate_usd, models_for, norm_task, order_queue, route)
import safe_output

SIZE = {"task_a": 256, "task_b": 640}
ORIGINAL_NAMES = ("manifest.json", "prefill.json")


def load_pack(pack):
    """Return (pack_dir, manifest or None, prefill or None, items) with items in manifest order."""
    if os.path.isdir(pack):
        pack_dir = pack
        mp, pp = os.path.join(pack, "manifest.json"), os.path.join(pack, "prefill.json")
        man = json.load(open(mp)) if os.path.exists(mp) else None
        pre = json.load(open(pp)) if os.path.exists(pp) else None
    else:
        pack_dir = os.path.dirname(os.path.abspath(pack))
        d = json.load(open(pack))
        if isinstance(d, dict) and "prefill_id" in d:
            pre = d
            mp = os.path.join(pack_dir, "manifest.json")
            man = json.load(open(mp)) if os.path.exists(mp) else None
        else:
            man, pre = d, None
    base = man if man is not None else pre
    frames = base if isinstance(base, list) else base["frames"]
    hints, pre_by_file = {}, {}
    if isinstance(man, dict):
        hints = {f.get("file"): f["hint_xy"] for f in man["frames"] if f.get("hint_xy")}
    if isinstance(pre, dict):
        pre_by_file = {f.get("file"): f for f in pre["frames"]}
    items = []
    for i, f in enumerate(frames):
        pf = pre_by_file.get(f.get("file"), {})
        items.append({"index": i, "id": f.get("id") or os.path.splitext(os.path.basename(f.get("file", str(i))))[0],
                      "file": f.get("file"), "frame": f.get("frame", f.get("clip_frame", pf.get("clip_frame"))),
                      "hint_xy": f.get("hint_xy") or hints.get(f.get("file")),
                      "crop_window": f.get("crop_window"), "panels": f.get("panels"), "entry": f})
    return pack_dir, man, pre, items


def crop_window(task, item, W=1920, H=1080):
    if item.get("crop_window"):
        x0, y0, S, _ = item["crop_window"]
        return int(x0), int(y0), int(S)
    S = SIZE[task]
    cx, cy = item["hint_xy"] if item.get("hint_xy") else (W / 2, H / 2)
    if task == "task_a":  # centred crop, black padding outside the frame
        return int(round(cx - S / 2)), int(round(cy - S / 2)), S
    # Task B tile: kept inside the frame
    return int(max(0, min(W - S, round(cx - S / 2)))), int(max(0, min(H - S, round(cy - S / 2)))), S


def crop_padded(im, x0, y0, S):
    p = cv2.copyMakeBorder(im, S, S, S, S, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    c = p[y0 + S:y0 + 2 * S, x0 + S:x0 + 2 * S]
    assert c.shape[:2] == (S, S)
    return c


class Video:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open video {path}")
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def read(self, idx):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(0, min(self.n - 1, idx))))
        ok, f = self.cap.read()
        if not ok:
            raise RuntimeError(f"cannot decode frame {idx}")
        return f


def build_panels(task, items, pack_dir, video, panel_dir, panels_root=None):
    """Write t-4, t, t+4 PNG panels per item. Target t comes from the pack frame JPG when present
    (pixel-identical to the source crop); t-4 / t+4 come from the video."""
    os.makedirs(panel_dir, exist_ok=True)
    vid = Video(video) if video else None
    out = {}
    for it in items:
        panels = {}
        if it.get("panels"):
            for k in ("tm4", "t", "tp4"):
                panels[k] = open(os.path.join(panels_root or pack_dir, it["panels"][k]), "rb").read()
            out[it["id"]] = panels
            continue
        if it["frame"] is None:
            raise SystemExit(f"item {it['id']} has no frame index")
        target = None
        if it.get("file") and os.path.exists(os.path.join(pack_dir, it["file"])):
            target = cv2.imread(os.path.join(pack_dir, it["file"]))
        if target is None:
            if vid is None:
                raise SystemExit(f"item {it['id']}: no frame image and no --video")
            target = vid.read(it["frame"])
        H, W = target.shape[:2]
        x0, y0, S = crop_window(task, it, W, H)
        imgs = {"t": crop_padded(target, x0, y0, S)}
        for off, name in ((-4, "tm4"), (4, "tp4")):
            if vid is None:
                raise SystemExit("--video is required to extract t-4 / t+4 panels")
            imgs[name] = crop_padded(vid.read(it["frame"] + off), x0, y0, S)
        for k, im in imgs.items():
            fp = os.path.join(panel_dir, f"{it['id']}_{k}.png")
            ok, encoded = cv2.imencode(".png", im)
            if not ok:
                raise RuntimeError(f"cannot encode panel {fp}")
            with safe_output.cli_open(fp, "wb") as fh:
                fh.write(encoded.tobytes())
            panels[k] = open(fp, "rb").read()
        it["crop_window_used"] = [x0, y0, S, S]
        out[it["id"]] = panels
    return out


def run_cascade(task, rule, items, panels, cache, budget, concurrency, caller=clients.call_model):
    """Run the first model on all items, then the second model only where the rule escalates."""
    ms = models_for(rule)
    first = ms[0]
    second = ms[1] if len(ms) > 1 else None
    ids = [it["id"] for it in items]
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        res1 = dict(zip(ids, ex.map(lambda it: caller(first, task, panels[it["id"]], cache, budget), items)))
        esc_ids = [i for i in ids if second and escalates(rule, answer_from_parsed(res1[i].get("parsed"), task))]
        res2 = dict(zip(esc_ids, ex.map(lambda i: caller(second, task, panels[i], cache, budget), esc_ids))) if esc_ids else {}
    return first, second, res1, res2


def write_sorted(out_dir, man, pre, items, decisions):
    order = order_queue([dict(decisions[it["id"]], index=it["index"], file=it["file"]) for it in items])
    written = []
    for src, name in ((man, "manifest_sorted.json"), (pre, "prefill_sorted.json")):
        if src is None:
            continue
        frames = src if isinstance(src, list) else src["frames"]
        by_file = {f.get("file"): f for f in frames}
        new_frames = []
        for o in order:
            f = dict(by_file.get(o["file"], items[o["index"]]["entry"]))
            if "k" in f:
                f["k"] = len(new_frames)
            f["triage"] = {"rank": o["rank"], "tier": o["tier"], "rule": o["rule"]}
            new_frames.append(f)
        assert len(new_frames) == len(items) == len(frames), "item count changed"
        if isinstance(src, list):
            dst = new_frames
        else:
            dst = dict(src)
            dst["frames"] = new_frames
            dst["triage_sorted"] = {"version": "v1.0", "note": "Reordered copy; original file unchanged. No frames removed."}
        fp = os.path.join(out_dir, name)
        with safe_output.cli_open(fp, "w") as fh:
            json.dump(dst, fh, indent=1)
        written.append(fp)
    return order, written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", help="pack directory, or a manifest/prefill JSON file")
    ap.add_argument("--video", help="source video the pack frames were extracted from")
    ap.add_argument("--task", default="task_b", help="task_b (640 tiles, default) or task_a (256 candidate crops)")
    ap.add_argument("--rule", default=None, help="cascade rule; default per task: " + json.dumps(DEFAULT_RULE))
    ap.add_argument("--dry-run", action="store_true", help="build panels and estimate cost; no API calls, no sorted manifest")
    ap.add_argument("--max-usd", type=float, default=None, help="stop issuing calls once spend would exceed this (USD)")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--out-dir", default=None, help="where to write outputs (default: the pack directory)")
    ap.add_argument("--cache", default=None, help="JSONL cache path (default: <out-dir>/triage_cache.jsonl)")
    ap.add_argument("--panels-root", default=None, help="root for pre-built panel paths in list manifests")
    safe_output.add_cli_args(ap)
    a = ap.parse_args(argv)

    task = norm_task(a.task)
    rule = a.rule or DEFAULT_RULE[task]
    if rule not in RULES:
        raise SystemExit(f"unknown rule {rule}; choices: {sorted(RULES)}")
    pack_dir, man, pre, items = load_pack(a.pack)
    out_dir = a.out_dir or pack_dir
    originals = {name: os.path.join(pack_dir, name) for name in ORIGINAL_NAMES if os.path.exists(os.path.join(pack_dir, name))}
    before = {name: open(path, "rb").read() for name, path in originals.items()}
    targets = [os.path.join(out_dir, "triage_report.json")]
    if not a.dry_run:
        if man is not None:
            targets.append(os.path.join(out_dir, "manifest_sorted.json"))
        if pre is not None:
            targets.append(os.path.join(out_dir, "prefill_sorted.json"))
    for it in items:
        if not it.get("panels") and it.get("frame") is not None:
            targets.extend(os.path.join(out_dir, "triage_panels", f"{it['id']}_{k}.png") for k in ("tm4", "t", "tp4"))
    safe_output.configure_cli(a, targets)
    os.makedirs(out_dir, exist_ok=True)
    panels = build_panels(task, items, pack_dir, a.video, os.path.join(out_dir, "triage_panels"), a.panels_root)
    n = len(items)
    est = estimate_usd(task, rule, n)
    report = {"version": "v1.0", "task": task, "rule": rule, "models": list(models_for(rule)), "items": n,
              "estimated_usd_upper_bound": round(est, 4), "max_usd": a.max_usd, "dry_run": a.dry_run}

    if a.dry_run:
        report["note"] = "dry run: panels built, no API calls made, no sorted manifest written"
        if a.max_usd is not None and est > a.max_usd:
            report["warning"] = "upper-bound estimate $%.4f exceeds --max-usd $%.4f" % (est, a.max_usd)
        json.dump(report, safe_output.cli_open(os.path.join(out_dir, "triage_report.json"), "w"), indent=1)
        print(json.dumps(report, indent=1))
        for name, path in originals.items():
            assert open(path, "rb").read() == before[name]
        return 0
    if a.max_usd is None:
        raise SystemExit("--max-usd is required for a live run (use --dry-run to estimate first)")

    cache = clients.JsonlCache(a.cache or os.path.join(out_dir, "triage_cache.jsonl"))
    budget = clients.Budget(a.max_usd)
    first, second, res1, res2 = run_cascade(task, rule, items, panels, cache, budget, a.concurrency)

    decisions, rows = {}, []
    for it in items:
        r1 = res1[it["id"]]
        r2 = res2.get(it["id"])
        by_model = {first: answer_from_parsed(r1.get("parsed"), task)}
        if r2 is not None:
            by_model[second] = answer_from_parsed(r2.get("parsed"), task)
        d = route(task, rule, sonnet=by_model.get(SONNET), astra=by_model.get(ASTRA))
        d.update(id=it["id"], rule=rule)
        decisions[it["id"]] = d
        rows.append({"id": it["id"], "file": it["file"], "frame": it["frame"], "tier": d["tier"],
                     "decided_by": d["decided_by"], "escalated": d["escalated"],
                     "calls": {m: {k: r.get(k) for k in ("parsed", "error", "parse_error", "skipped", "cached", "cost_usd",
                                                          "latency_s", "input_tokens", "output_tokens", "attempts")}
                               for m, r in ((first, r1), (second, r2)) if r is not None}})
    order, written = write_sorted(out_dir, man, pre, items, decisions)
    rank = {o["id"]: o["rank"] for o in order}
    for r in rows:
        r["rank"] = rank[r["id"]]
    all_calls = list(res1.values()) + list(res2.values())
    report.update(
        spent_usd=round(sum(c.get("cost_usd", 0.0) for c in all_calls), 6),
        cached_calls=sum(1 for c in all_calls if c.get("cached")),
        api_calls=sum(1 for c in all_calls if not c.get("cached") and c.get("skipped") != "max_usd"),
        skipped_max_usd=sum(1 for c in all_calls if c.get("skipped") == "max_usd"),
        failed_calls=sum(1 for c in all_calls if c.get("error") or c.get("parse_error")),
        tier_counts={str(t): sum(1 for o in order if o["tier"] == t) for t in (1, 2, 3)},
        items_out=len(order), written=written, queue=sorted(rows, key=lambda r: r["rank"]))
    assert report["items_out"] == n
    json.dump(report, safe_output.cli_open(os.path.join(out_dir, "triage_report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "queue"}, indent=1))
    for name, path in originals.items():
        assert open(path, "rb").read() == before[name]
    return 0


if __name__ == "__main__":
    sys.exit(main())
