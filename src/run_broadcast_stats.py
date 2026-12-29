#!/usr/bin/env python3
"""CLI: scoreboard OCR + local commentary alignment for one field hockey video.

Example:
    python run_broadcast_stats.py path/to/game.mp4 --out events.json

All OCR and speech-to-text runs locally.

Optional dependencies: rapidocr-onnxruntime, faster-whisper, and ffmpeg on the PATH.
Run from the repository root: python src/run_broadcast_stats.py path/to/game.mp4 --out events.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import commentary_events as ce  # noqa: E402
import scoreboard_ocr as sb  # noqa: E402
import safe_output


def parse_roi(text: Optional[str]) -> Optional[Tuple[float, float, float, float]]:
    if not text:
        return None
    parts = [float(p) for p in text.split(",")]
    if len(parts) != 4 or not all(0.0 <= p <= 1.0 for p in parts):
        raise argparse.ArgumentTypeError("ROI must be four fractions x0,y0,x1,y1 in [0, 1]")
    return tuple(parts)  # type: ignore[return-value]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--out", help="output JSON path (default: <video stem>_events.json next to this script)")
    p.add_argument("--interval", type=float, default=2.0, help="scoreboard sampling interval in seconds")
    p.add_argument("--hold", type=int, default=3, help="consecutive samples a new score must hold")
    p.add_argument("--roi", type=parse_roi, help="scorebug ROI as fractions x0,y0,x1,y1")
    p.add_argument("--minutes", type=float, help="minutes played for rate normalisation (default: video duration)")
    p.add_argument("--counts", help="optional JSON with confirmed counts per team: "
                   "{TEAM: {shots, saves, shots_on_goal_against, pc_for, pc_goals_for}}")
    p.add_argument("--whisper-model", default="base.en", help="local faster-whisper model (tiny.en, base.en, small.en)")
    p.add_argument("--model-dir", default=os.environ.get("BROADCAST_STATS_MODEL_DIR"),
                   help="directory for local faster-whisper model files")
    p.add_argument("--cpu-threads", type=int, default=8)
    p.add_argument("--skip-commentary", action="store_true")
    p.add_argument("--skip-scoreboard", action="store_true")
    p.add_argument("--include-samples", action="store_true", help="include every scoreboard sample in the output")
    p.add_argument("--include-transcript", action="store_true", help="include transcript segments in the output")
    safe_output.add_cli_args(p)
    return p


def compact_timeline(samples, debounced) -> list:
    """Collapse consecutive identical complete readings into runs."""
    runs = []
    for s in samples:
        if not s.valid or not s.scores or None in s.scores:
            key = None
        else:
            key = (tuple(s.scores), s.period)
        if runs and runs[-1]["_key"] == key:
            runs[-1]["t_end"] = round(s.t, 2)
            runs[-1]["samples"] += 1
        else:
            runs.append({"_key": key, "t_start": round(s.t, 2), "t_end": round(s.t, 2), "samples": 1,
                         "scores": list(key[0]) if key else None,
                         "period": key[1] if key else None,
                         "readable": key is not None})
    for r in runs:
        r.pop("_key")
    return runs


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    video = args.video
    if not os.path.isfile(video):
        print("video not found: %s" % video, file=sys.stderr)
        return 2
    out_path = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        os.path.splitext(os.path.basename(video))[0] + "_events.json")

    safe_output.configure_cli(args, [out_path])

    result: dict = {
        "video": os.path.basename(video),
        "processing": "100% local (RapidOCR ONNX on CPU, faster-whisper int8 on CPU)",
    }

    # Scoreboard
    teams = []
    goals = []
    final_scores = None
    if not args.skip_scoreboard:
        sbres = sb.extract_scoreboard(video, interval=args.interval, roi=args.roi)
        layout = sbres["layout"]
        teams = list(layout["teams"]) if layout else []
        deb = sb.debounce_scores(sbres["samples"], hold=args.hold,
                                 teams=tuple(teams) if teams else None)
        present = sbres["scoreboard_present"] and deb["final_scores"] is not None
        if present:
            goals = deb["goals"]
            final_scores = deb["final_scores"]
        score_tl = compact_timeline(sbres["samples"], deb) if layout else []
        clocks = sorted({s.clock for s in sbres["samples"] if s.clock})
        periods = []
        for s in sbres["samples"]:
            if s.period and (not periods or periods[-1] != s.period):
                periods.append(s.period)
        result["scoreboard"] = {
            "scoreboard_present": bool(present),
            "layout": layout,
            "teams": teams,
            "interval_s": args.interval,
            "hold_samples": args.hold,
            "samples_total": sbres["samples_total"],
            "samples_scorebug_visible": sbres["samples_scorebug_visible"],
            "samples_complete_scores": sbres["samples_complete_scores"],
            "final_scores": final_scores,
            "periods_seen": periods,
            "clock_present": bool(clocks),
            "score_timeline": score_tl,
            "confirmed_timeline": deb["timeline"] if present else [],
            "goals": goals,
            "corrections": deb["corrections"],
            "rejected_glitches": deb["rejected_glitches"],
            "runtime_s": sbres["runtime_s"],
            "video_info": sbres["video"],
        }
        if args.include_samples:
            result["scoreboard"]["samples"] = [s.to_dict() for s in sbres["samples"]]
        duration_s = sbres["video"]["duration_s"]
    else:
        result["scoreboard"] = {"scoreboard_present": False, "skipped": True}
        duration_s = sb.video_info(video)["duration_s"]

    # Commentary
    if not args.skip_commentary:
        cres = ce.run_commentary(video, args.whisper_model, args.model_dir, args.cpu_threads)
        events = cres.get("events", [])
        commentary_segments = [ce.Segment(float(x["start"]), float(x["end"]), x["text"])
                              for x in cres.get("segments", [])]
        score_mentions = (ce.extract_score_mentions(commentary_segments)
                          if cres.get("commentary_present") else [])
        aligned = (ce.align_goals(goals, events, score_mentions=score_mentions)
                   if result["scoreboard"]["scoreboard_present"] else [])
        commentary = {k: v for k, v in cres.items() if k != "segments"}
        commentary["aligned_goals"] = aligned
        commentary["score_mentions"] = score_mentions
        commentary["penalty_corners"] = ce.link_pc_outcomes(
            events, goals, result["scoreboard"]["scoreboard_present"])
        unaligned_goal_calls = []
        if result["scoreboard"]["scoreboard_present"]:
            for e in events:
                if e["type"] != "goal":
                    continue
                if not any(g["t"] - 20.0 <= e["t"] <= g["t"] + 15.0 for g in goals):
                    unaligned_goal_calls.append({"t": e["t"], "phrase": e["phrase"], "snippet": e["snippet"]})
        commentary["goal_calls_without_scoreboard_goal"] = unaligned_goal_calls
        if args.include_transcript:
            commentary["segments"] = cres.get("segments", [])
        result["commentary"] = commentary
    else:
        result["commentary"] = {"commentary_present": False, "skipped": True, "events": []}

    # Rates
    minutes = args.minutes if args.minutes else (round(duration_s / 60.0, 3) if duration_s else None)
    extras = {}
    if args.counts:
        with open(args.counts) as f:
            extras = json.load(f)
    # Commentary-derived counts are candidates only; use them for shots / PCs
    # only when no confirmed counts were supplied, and mark them as such.
    cands = {}
    if not extras and result["commentary"].get("commentary_present"):
        counts = result["commentary"].get("event_counts", {})
        cands = {"shots_mentioned": counts.get("shot", 0),
                 "saves_mentioned": counts.get("save", 0) + counts.get("defensive_save", 0),
                 "penalty_corners_mentioned": counts.get("penalty_corner", 0)}
    if result["scoreboard"]["scoreboard_present"] and teams:
        # Rates describe the video analysed. If the clip starts mid-match the
        # scorebug already shows earlier goals, so count only the increments
        # seen in the clip (per team) instead of the displayed score.
        confirmed_tl = result["scoreboard"].get("confirmed_timeline") or []
        initial = confirmed_tl[0]["scores"] if confirmed_tl else list(final_scores)
        goals_in_clip = [sum(1 for g in goals if g.get("side") == side) for side in ("left", "right")]
        result["scoreboard"]["initial_scores"] = list(initial)
        result["scoreboard"]["goals_in_clip"] = dict(zip(teams, goals_in_clip))
        mid_match = list(initial) != [0, 0]
        rate_scores = goals_in_clip if mid_match else final_scores
        rates = sb.compute_match_rates(teams, rate_scores, minutes, extras)
        basis = "confirmed counts file" if extras else "scoreboard goals only"
        if mid_match and not extras:
            basis = "scoreboard goals scored within this clip (clip starts mid-match)"
    else:
        rates = {}
        basis = "no scoreboard: goals unknown, score-derived rates not computed"
    result["rates"] = {
        "minutes_played": minutes,
        "minutes_basis": "user supplied" if args.minutes else "video duration",
        "counts_basis": basis,
        "teams": rates,
        "commentary_candidate_counts": cands,
    }
    result["runtime_s"] = round(time.time() - t0, 2)

    with safe_output.cli_open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(json.dumps({
        "out": out_path,
        "scoreboard_present": result["scoreboard"].get("scoreboard_present"),
        "final_scores": result["scoreboard"].get("final_scores"),
        "goals": len(result["scoreboard"].get("goals", [])),
        "commentary_present": result["commentary"].get("commentary_present"),
        "commentary_events": len(result["commentary"].get("events", [])),
        "runtime_s": result["runtime_s"],
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
