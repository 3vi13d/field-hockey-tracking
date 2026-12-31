#!/usr/bin/env python3
"""Required QA step for every promotion. Checks both games' pre-delivery QA and both rendered films.

A missing film, input or result fails. There is no option to skip the rendered-film check.
Cases that passed on the previously promoted films remain required, even if a candidate also
loses them in its drawn-names data.

python promotion_qa_gate.py --inputs inputs.json --run-dir NEW_RUN_DIR

inputs.json: {"dn": {...}, "mc": {...}}, each with
  qa_args: argument list for pre_delivery_qa_gate_v8.py (without --out, --run-dir)
  video, tracks, drawn, cases, roster_root
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    with open(path) as f:
        return json.load(f)


def evaluate_film(game, film, required):
    problems = []
    if not isinstance(film, dict) or film.get("gate") != "rendered_film_gate" or film.get("game") != game:
        return ["rendered-film result missing or for another game"]
    if film.get("status") != "PASS":
        problems.append(f"rendered-film gate failed: {film.get('blocking_failures')}")
    if film.get("blocking_failures"):
        problems.append(f"blocking rendered-film failures: {film['blocking_failures']}")
    if "blocking_failures" not in film:
        problems.append("rendered-film result has no blocking_failures field")
    rows = {c["id"]: c for c in film.get("case_results", [])}
    for cid in required.get("cases", []):
        c = rows.get(cid)
        if c is None or c.get("drawn") != "pass" or c.get("rendered_names") != "pass":
            problems.append(f"previously fixed case no longer passes: {cid}")
    config_path = HERE / "promotion_qa_config.json"
    stage_cfg = read(config_path).get("single_digit_cases", {}) if config_path.is_file() else {}
    if stage_cfg.get(game):
        try:
            stage_required = read(HERE / stage_cfg[game])["cases"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            problems.append(f"required single-digit cases unavailable: {e}")
            stage_required = []
        for c in stage_required:
            row = rows.get(c["id"], {})
            if row.get("stage") != "single_digit" or row.get("drawn") != "pass":
                problems.append(f"single-digit case missing or failed: {c['id']}")
    if game == "mc":
        corr = film.get("mc_corrections")
        if not corr:
            problems.append("Ed's MC corrections were not checked")
        else:
            got = {r["id"]: r for r in corr.get("rows", [])}
            sys.path.insert(0, str(HERE))
            try:
                import rendered_film_gate as fg
                known_unnamed = {e["id"] for e in fg.known_failures("mc") if e["id"] in fg.KNOWN_UNNAMED_MC}
            except (OSError, ValueError, TypeError, ImportError) as e:
                problems.append(f"known-failures list invalid: {e}")
                known_unnamed = set()
            finally:
                sys.path.remove(str(HERE))
            for cid in required.get("corrections", []):
                if cid not in got:
                    problems.append(f"MC correction missing or failed: {cid}")
                elif not got[cid].get("scoring_passed"):
                    if cid in known_unnamed and got[cid].get("unnamed_miss") is True:
                        continue
                    problems.append(f"MC correction missing or failed: {cid}")
    return problems


def evaluate_pre_delivery(game, checks, preexisting):
    """New pre-delivery failures block promotion, except exactly listed DN umpire frames."""
    sys.path.insert(0, str(HERE))
    import rendered_film_gate as fg
    known, blocking = [], []
    try:
        allowed = {int(e["id"].split(":", 1)[1]): e for e in fg.known_failures(game, check="umpire_identity_count")}
    except (OSError, ValueError, TypeError, IndexError) as e:
        return [], sorted(checks), [f"known-failures list invalid: {e}"]
    finally:
        sys.path.remove(str(HERE))
    for k, v in sorted(checks.items()):
        if v.get("status") in ("PASS", "NOT_APPLICABLE") or k in preexisting:
            continue
        if game == "dn" and k == "umpire_identity_count" and v.get("status") == "FAIL":
            frames = v.get("duplicate_label_frame_ids")
            if (isinstance(frames, list) and frames and len(frames) == v.get("duplicate_label_frames")
                    and not v.get("label_switches") and all(type(f) is int and f in allowed for f in frames)):
                known.extend(dict(check=k, id=f"frame:{f}", tracking=allowed[f]["tracking"]) for f in frames)
                continue
        blocking.append(k)
    extra = [] if "umpire_labels" in checks else ["pre-delivery QA did not run the umpire_labels check"]
    return known, blocking, extra


def load_gate_config():
    cfg = read(HERE / "promotion_qa_config.json")
    floors_file = cfg.get("score_floors_file")
    if floors_file:
        cfg["score_floors"] = read(HERE / Path(floors_file).expanduser())["score_floors"]
    return cfg


def score_floor_problems(game, score, floors):
    """Precision and coverage are separate; coverage may not fall below the promoted baseline."""
    if not isinstance(score, dict) or score.get("scorer_version") != floors["scorer_version"]:
        return [f"{game}: corrected score missing"]
    problems = []
    f = floors[game]
    try:
        pn, pd = score["precision_num"], score["precision_den"]
        cn, cd = score["coverage_num"], score["coverage_den"]
        if not pd or not cd:
            return [f"{game}: empty score denominator"]
        precision = f.get("precision")
        if precision and "numerator" in precision:
            if pn * precision["denominator"] < precision["numerator"] * pd:
                problems.append(f"{game}: precision {pn}/{pd} is below {precision['numerator']}/{precision['denominator']}")
            elif pn < precision.get("minimum_correct", 0):
                problems.append(f"{game}: precision {pn}/{pd} has fewer than {precision['minimum_correct']} correct names")
        elif precision and 100 * pn < precision["minimum_pct"] * pd:
            problems.append(f"{game}: precision {pn}/{pd} is below {precision['minimum_pct']}%")
        base = f["coverage"]
        if cn * base["denominator"] < base["numerator"] * cd:
            problems.append(f"{game}: coverage {cn}/{cd} is below {base['numerator']}/{base['denominator']}")
    except (KeyError, TypeError):
        problems.append(f"{game}: precision or coverage missing")
    if game == "mc":
        if score.get("corrections_n") != floors["mc_corrections"]["total"]:
            problems.append("mc: corrected corrections not scored")
        elif score.get("corrections_passed", -1) < floors["mc_corrections"]["minimum_passed"]:
            problems.append(f"mc: corrections {score.get('corrections_passed')}/{score['corrections_n']} below floor")
        failed = score.get("corrections_failed", [])
        try:
            sys.path.insert(0, str(HERE))
            import rendered_film_gate as fg
            allowed = {e["id"] for e in fg.known_failures("mc") if e["id"] in fg.KNOWN_UNNAMED_MC}
        except (OSError, ValueError, TypeError, ImportError) as e:
            return problems + [f"known-failures list invalid: {e}"]
        finally:
            if str(HERE) in sys.path:
                sys.path.remove(str(HERE))
        extra = [c for c in failed if c not in allowed]
        if extra:
            problems.append(f"mc: failed corrections not on the known-failures list: {extra}")
    return problems


def score_inputs(game, g, root, drawn, run, floors):
    live = (Path(root) / "v6_5" / "score_names.py" if game == "mc"
            else Path(root) / "v6_14_camera_pan" / "heldout_scoring" / "score_names_v2.py")
    source = HERE / ("score_names_mc.py" if game == "mc" else "score_names_dn_v2.py")
    cwd = os.getcwd()
    old_argv = sys.argv
    old_env = os.environ.get("FHT_RUN_DIR")
    try:
        os.chdir(root)
        sys.argv = [str(live)]
        os.environ["FHT_RUN_DIR"] = str(run)
        import pickle
        env = {"__name__": "sn", "__file__": str(live)}
        exec(compile(source.read_text(), str(live), "exec"), env)
        if game == "dn":
            corr = floors["dn_label_correction"]
            env["LABEL_CORRECTION_FILES"] = list(env["LABEL_CORRECTION_FILES"]) + [corr]
            env["LAB"] = env["apply_label_corrections"](env["LAB"], [corr])
            env["SEGS"] = env["apply_segment_splits"](env["SEGS"], env["LAB"], [corr])
        path = Path(drawn)
        with open(path if path.is_absolute() else Path(root) / path, "rb") as f:
            data = pickle.load(f)
        data = data["drawn"] if isinstance(data, dict) and "drawn" in data else data
        s = env["score"](data)
        s = {k: v for k, v in s.items() if k != "rows"}
        if game == "mc":
            rows = env["score_corrections"](data)
            s.update(corrections_n=len(rows), corrections_passed=sum(bool(r["passed"]) for r in rows),
                     corrections_failed=[r["id"] for r in rows if not r["passed"]])
        return s
    finally:
        os.chdir(cwd)
        sys.argv = old_argv
        if old_env is None:
            os.environ.pop("FHT_RUN_DIR", None)
        else:
            os.environ["FHT_RUN_DIR"] = old_env


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args(argv)
    cfg = load_gate_config()
    inputs = read(a.inputs)
    run = Path(a.run_dir).resolve()
    if not run.is_dir():
        ap.error("--run-dir must be an existing new run folder created with safe_output")
    report = run / "promotion_qa_gate.json"
    if report.exists():
        ap.error(f"refusing to overwrite {report}")
    qa = Path(cfg["qa_gate"])
    film_gate = HERE / "rendered_film_gate.py"
    result = {}
    for game in ("dn", "mc"):
        g = inputs.get(game)
        need = ("qa_args", "video", "tracks", "drawn", "cases", "roster_root")
        if not isinstance(g, dict) or any(not g.get(k) for k in need):
            result[game] = dict(status="FAIL", problems=["missing inputs or rendered film"])
            continue
        qa_args = [str(x) for x in g["qa_args"]]
        if any(x.split("=")[0] in ("--out", "--run-dir") for x in qa_args):
            result[game] = dict(status="FAIL", problems=["qa_args must not set --out or --run-dir"])
            continue
        root = str(Path(g["roster_root"]).resolve())

        def absolute(p):
            p = Path(p)
            return str(p if p.is_absolute() else (Path(root) / p))

        def qa_value(*flags):
            for i, x in enumerate(qa_args):
                if x in flags and i + 1 < len(qa_args):
                    return qa_args[i + 1]
                for fl in flags:
                    if x.startswith(fl + "="):
                        return x.split("=", 1)[1]
            return None

        mismatched = []
        for key, flag in (("video", "--video"), ("tracks", "--tracks"), ("drawn", "--drawn")):
            v = qa_value(flag)
            if v is None or os.path.realpath(absolute(v)) != os.path.realpath(absolute(g[key])):
                mismatched.append(key)
        if mismatched:
            result[game] = dict(status="FAIL", problems=[f"QA and film inputs differ or are missing: {mismatched}"])
            continue

        try:
            floors = cfg["score_floors"]
            scores = score_inputs(game, g, root, g["drawn"], run, floors)
            scoring_problems = score_floor_problems(game, scores, floors)
            with open(run / f"{game}_scores.json", "x") as f:
                json.dump(scores, f, indent=1, default=str)
        except (OSError, ValueError, KeyError, TypeError) as e:
            scoring_problems = [f"{game}: scoring failed: {e}"]

        pre_delivery_known = []
        qa_out = run / f"{game}_pre_delivery_qa.json"
        film_out = run / f"{game}_rendered_film_gate.json"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        q = subprocess.run([sys.executable, "-B", str(qa), *qa_args, "--out", str(qa_out), "--run-dir", str(run)],
                           cwd=root, env=env, capture_output=True, text=True)
        cmd = [sys.executable, "-B", str(film_gate), "--game", game,
               "--video", absolute(g["video"]), "--tracks", absolute(g["tracks"]), "--drawn", absolute(g["drawn"]),
               "--cases", absolute(g["cases"]), "--eval-dir", str(qa.parent), "--roster-root", root,
               "--out", str(film_out), "--run-dir", str(run)]
        if game == "mc":
            cmd += ["--mc-root", root]
        renderer = qa_value("--renderer")
        layout = g.get("label_layout")
        if layout:
            for lp in (layout if isinstance(layout, list) else [layout]):
                cmd += ["--label-layout", absolute(lp)]
        elif renderer and os.path.isfile(absolute(renderer)) and "def place_labels(" not in Path(absolute(renderer)).read_text():
            cmd += ["--legacy-label-positions"]
        if g.get("single_digit"):
            cmd += ["--single-digit", absolute(g["single_digit"])]
        if g.get("single_digit_tracks"):
            cmd += ["--single-digit-tracks", absolute(g["single_digit_tracks"])]
        fg = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
        film = read(film_out) if film_out.is_file() else None
        problems = evaluate_film(game, film, cfg["required"][game])
        problems.extend(scoring_problems)
        if fg.returncode != 0 and not problems:
            problems.append(f"rendered-film gate exited {fg.returncode}: {fg.stderr[-1000:]}")
        old = read(qa_out) if qa_out.is_file() else None
        if old is None:
            problems.append(f"pre-delivery QA produced no result: {q.stderr[-1000:]}")
        else:
            # Some pre-existing QA failures remain open on the promoted base. New failures block promotion.
            pre_known, new_fail, extra = evaluate_pre_delivery(game, old.get("checks", {}), cfg["preexisting_qa_failures"][game])
            problems.extend(extra)
            pre_delivery_known.extend(pre_known)
            if new_fail:
                problems.append(f"new pre-delivery QA failures: {new_fail}")
        result[game] = dict(status="FAIL" if problems else "PASS", problems=problems,
                            pre_delivery_qa=str(qa_out), pre_delivery_status=None if old is None else old.get("overall"),
                            rendered_film_gate=str(film_out),
                            known_failures=pre_delivery_known if film is None else list(film.get("known_failures", [])) + pre_delivery_known)
    status = "PASS" if all(result[g]["status"] == "PASS" for g in ("dn", "mc")) else "FAIL"
    with open(report, "x") as f:
        json.dump(dict(status=status, games=result), f, indent=1)
    print(json.dumps(dict(status=status, games={g: dict(status=r["status"], problems=r["problems"],
                                                          known_failures=r.get("known_failures", [])) for g, r in result.items()})))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
