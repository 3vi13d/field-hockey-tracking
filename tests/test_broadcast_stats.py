"""Unit tests for the local scoreboard OCR and commentary alignment module."""
import os
import sys

import pytest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import commentary_events as ce  # noqa: E402
import scoreboard_ocr as sb  # noqa: E402


def samples_from(readings, period="1ST", step=2.0, valid=True):
    out = []
    for i, r in enumerate(readings):
        if r is None:
            out.append(sb.ScoreboardSample(t=i * step, valid=False))
        else:
            out.append(sb.ScoreboardSample(t=i * step, valid=valid, teams=("AAA", "BBB"),
                                           scores=tuple(r), period=period))
    return out


# ---------------------------------------------------------------------------
# Parser helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("1st", "1ST"), ("2nd", "2ND"), ("3RD", "3RD"), ("4th", "4TH"),
    ("lst", "1ST"), ("Q2", "Q2"), ("3Q", "Q3"), ("HT", "HT"), ("OT", "OT"),
    ("Final", "FINAL"), ("DN", None), ("0", None), ("12:30", None),
])
def test_normalize_period(text, expected):
    assert sb.normalize_period(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("12:30", "12:30"), ("7:05", "07:05"), ("07.05", "07:05"),
    ("12:75", None), ("123", None), ("1st", None),
])
def test_normalize_clock(text, expected):
    assert sb.normalize_clock(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("0", 0), ("3", 3), ("12", 12), ("O", 0), ("l", 1), ("B", 8),
    ("DN", None), ("BI", None), ("123", None), ("", None),
])
def test_parse_score_text(text, expected):
    assert sb.parse_score_text(text) == expected


def _layout():
    # Team codes on one row, scores below them, like a typical corner scorebug.
    return sb.Layout(roi_name="top_left", roi=(0, 0, 0.34, 0.26), teams=("AAA", "BBB"),
                     team_boxes=((116, 64, 161, 90), (336, 64, 399, 90)))


def test_parse_boxes_reads_scores_period_and_clock():
    boxes = [
        sb.TextBox("AAA", 0.99, 116, 64, 161, 90),
        sb.TextBox("BBB", 0.99, 336, 64, 399, 90),
        sb.TextBox("2", 0.8, 176, 118, 210, 157),
        sb.TextBox("1", 0.8, 290, 118, 325, 158),
        sb.TextBox("2nd", 0.9, 233, 197, 272, 224),
        sb.TextBox("08:15", 0.9, 420, 197, 480, 224),
        sb.TextBox("7", 0.9, 600, 20, 620, 40),  # outside the score band, ignored
    ]
    s = sb.parse_boxes(boxes, _layout(), 10.0)
    assert s.valid
    assert s.scores == (2, 1)
    assert s.period == "2ND"
    assert s.clock == "08:15"


def test_parse_boxes_ignores_logo_text_left_of_scores():
    boxes = [
        sb.TextBox("AAA", 0.99, 116, 64, 161, 90),
        sb.TextBox("BBB", 0.99, 336, 64, 399, 90),
        sb.TextBox("BI", 0.6, 62, 116, 102, 152),  # logo misread, not a score
        sb.TextBox("0", 0.7, 290, 118, 325, 158),
        sb.TextBox("1st", 0.9, 233, 197, 272, 224),
    ]
    s = sb.parse_boxes(boxes, _layout(), 4.0)
    assert s.valid
    assert s.scores == (None, 0)


def test_parse_boxes_marks_hidden_scorebug_invalid():
    s = sb.parse_boxes([sb.TextBox("Something", 0.9, 10, 10, 80, 30)], _layout(), 0.0)
    assert not s.valid


def test_team_pair_detection_requires_two_codes_on_one_row():
    ok = sb._find_team_pair([sb.TextBox("AAA", 0.9, 100, 60, 150, 90),
                             sb.TextBox("BBB", 0.9, 330, 62, 390, 90)])
    assert ok is not None and ok[0].text == "AAA"
    stacked = sb._find_team_pair([sb.TextBox("AAA", 0.9, 100, 60, 150, 90),
                                  sb.TextBox("BBB", 0.9, 100, 160, 150, 190)])
    assert stacked is None


# ---------------------------------------------------------------------------
# Debouncer
# ---------------------------------------------------------------------------

def test_debouncer_rejects_single_sample_glitch():
    readings = [(0, 0)] * 5 + [(1, 0)] + [(0, 0)] * 5
    d = sb.debounce_scores(samples_from(readings), hold=3, teams=("AAA", "BBB"))
    assert d["goals"] == []
    assert d["final_scores"] == [0, 0]
    assert len(d["rejected_glitches"]) == 1
    assert d["rejected_glitches"][0]["scores"] == [1, 0]


def test_debouncer_rejects_two_sample_glitch():
    readings = [(0, 0)] * 4 + [(0, 1), (0, 1)] + [(0, 0)] * 4
    d = sb.debounce_scores(samples_from(readings), hold=3)
    assert d["goals"] == []
    assert len(d["rejected_glitches"]) == 1


def test_debouncer_detects_real_goal_with_first_seen_timestamp():
    readings = [(0, 0)] * 5 + [(1, 0)] * 6
    d = sb.debounce_scores(samples_from(readings), hold=3, teams=("AAA", "BBB"))
    assert len(d["goals"]) == 1
    g = d["goals"][0]
    assert g["team"] == "AAA"
    assert g["t"] == 10.0  # first sample showing 1-0
    assert g["score_before"] == [0, 0] and g["score_after"] == [1, 0]
    assert d["final_scores"] == [1, 0]


def test_debouncer_handles_unreadable_samples_inside_new_score():
    readings = [(0, 0)] * 3 + [(0, 1), None, (0, 1), (0, 1)] + [(0, 1)] * 2
    d = sb.debounce_scores(samples_from(readings), hold=3, teams=("AAA", "BBB"))
    assert len(d["goals"]) == 1
    assert d["goals"][0]["team"] == "BBB"
    assert d["goals"][0]["t"] == 6.0


def test_debouncer_multiple_goals_and_double_increment():
    readings = [(0, 0)] * 3 + [(0, 1)] * 3 + [(1, 1)] * 3 + [(3, 1)] * 3
    d = sb.debounce_scores(samples_from(readings), hold=3, teams=("AAA", "BBB"))
    assert [g["team"] for g in d["goals"]] == ["BBB", "AAA", "AAA", "AAA"]
    assert d["final_scores"] == [3, 1]


def test_debouncer_score_decrease_is_correction_not_goal():
    readings = [(1, 0)] * 4 + [(0, 0)] * 4
    d = sb.debounce_scores(samples_from(readings), hold=3)
    assert d["goals"] == []
    assert len(d["corrections"]) == 1
    assert d["final_scores"] == [0, 0]


def test_debouncer_no_overlay_fallback():
    d = sb.debounce_scores(samples_from([None] * 20), hold=3)
    assert d["final_scores"] is None
    assert d["goals"] == []
    assert d["timeline"] == []


def test_debouncer_partial_scores_are_ignored():
    ss = samples_from([(0, 0)] * 3)
    ss.append(sb.ScoreboardSample(t=6.0, valid=True, scores=(None, 1)))
    ss.append(sb.ScoreboardSample(t=8.0, valid=True, scores=(None, 1)))
    ss.append(sb.ScoreboardSample(t=10.0, valid=True, scores=(None, 1)))
    d = sb.debounce_scores(ss, hold=3)
    assert d["goals"] == []
    assert d["final_scores"] == [0, 0]


# ---------------------------------------------------------------------------
# Rates
# ---------------------------------------------------------------------------

def test_scoring_average_gaa_margin_per_60():
    r = sb.compute_team_rates(3, 1, 70)
    assert r["scoring_average"] == round(3 * 60 / 70, 2)
    assert r["goals_against_average"] == round(1 * 60 / 70, 2)
    assert r["scoring_margin"] == round(3 * 60 / 70 - 1 * 60 / 70, 2)
    assert r["shutout"] is False


def test_full_match_rates_equal_goals():
    r = sb.compute_team_rates(2, 2, 60)
    assert r["scoring_average"] == 2.0
    assert r["goals_against_average"] == 2.0
    assert r["scoring_margin"] == 0.0


def test_shutout_and_save_pct():
    r = sb.compute_team_rates(1, 0, 60, saves=7)
    assert r["shutout"] is True
    assert r["save_pct"] == 100.0
    r2 = sb.compute_team_rates(1, 3, 60, saves=9)
    assert r2["save_pct"] == 75.0
    r3 = sb.compute_team_rates(1, 2, 60, shots_on_goal_against=8)
    assert r3["saves"] == 6
    assert r3["save_pct"] == 75.0


def test_shot_conversion_and_pc_rates():
    r = sb.compute_team_rates(2, 1, 60, shots=8, pc_for=4, pc_goals_for=1,
                              pc_against=5, pc_goals_against=1)
    assert r["shot_conversion_pct"] == 25.0
    assert r["pc_conversion_pct"] == 25.0
    assert r["pc_kill_pct"] == 80.0


def test_unknown_inputs_give_none_rates():
    r = sb.compute_team_rates(None, None, 5.0)
    for k in ("scoring_average", "goals_against_average", "scoring_margin", "shutout",
              "shot_conversion_pct", "save_pct", "pc_conversion_pct", "pc_kill_pct"):
        assert r[k] is None
    r2 = sb.compute_team_rates(0, 0, 5.0, shots=0, pc_for=0)
    assert r2["shot_conversion_pct"] is None
    assert r2["pc_conversion_pct"] is None


def test_match_rates_both_teams_and_pc_against_link():
    extras = {"AAA": {"pc_for": 2, "pc_goals_for": 1, "shots": 6},
              "BBB": {"pc_for": 3, "pc_goals_for": 0, "shots": 4}}
    rates = sb.compute_match_rates(["AAA", "BBB"], [2, 1], 60, extras)
    assert rates["AAA"]["goals_for"] == 2 and rates["AAA"]["goals_against"] == 1
    assert rates["BBB"]["goals_for"] == 1 and rates["BBB"]["goals_against"] == 2
    assert rates["AAA"]["penalty_corners_against"] == 3
    assert rates["AAA"]["pc_kill_pct"] == 100.0
    assert rates["BBB"]["pc_kill_pct"] == 50.0
    assert rates["AAA"]["shot_conversion_pct"] == round(100 * 2 / 6, 1)
    none_rates = sb.compute_match_rates(["AAA", "BBB"], None, 5.0)
    assert none_rates["AAA"]["scoring_average"] is None


# ---------------------------------------------------------------------------
# Commentary events
# ---------------------------------------------------------------------------

def segs(*items):
    out = []
    for start, text in items:
        words = []
        toks = text.split()
        dur = 0.4
        for j, tok in enumerate(toks):
            words.append({"start": start + j * dur, "end": start + (j + 1) * dur, "word": tok, "prob": 0.9})
        end = start + max(1, len(toks)) * dur
        out.append(ce.Segment(start, end, ce.clean_text(text), -0.3, 0.1, words))
    return out


def test_commentary_extracts_all_event_types():
    s = segs(
        (10.0, "Penalty corner coming up for the home side"),
        (20.0, "What a save by the keeper"),
        (30.0, "Cleared off the line by the post defender"),
        (40.0, "Green card for the defender"),
        (50.0, "That is a yellow card"),
        (60.0, "Straight red card there"),
        (70.0, "Great assist from the midfield"),
        (80.0, "Big shot from the top of the circle"),
        (90.0, "And she scores!"),
    )
    types = [e["type"] for e in ce.extract_events(s)]
    for t in ce.EVENT_TYPES:
        assert t in types, t


def test_commentary_goal_false_positives_filtered():
    s = segs(
        (5.0, "Good nose for the goal there"),
        (15.0, "Gets past, gets a goal over to Ada"),
        (25.0, "The keeper comes off her goal line"),
        (35.0, "Shot on goal"),
        (45.0, "In the front of the net for scoring position"),
    )
    assert [e for e in ce.extract_events(s) if e["type"] == "goal"] == []


def test_commentary_more_goal_false_positives_filtered():
    s = segs(
        (5.0, "Back to Ella given goal. Here we go."),
        (15.0, "It's blocked by the goal."),
        (25.0, "Give and goal, nice passing"),
    )
    assert [e for e in ce.extract_events(s) if e["type"] == "goal"] == []
    real = ce.extract_events(segs((40.0, "And it's a goal for the home side")))
    assert [e["type"] for e in real] == ["goal"]


def test_commentary_corner_alone_is_not_penalty_corner():
    s = segs((5.0, "Gets it down into the corner"), (15.0, "Short corner coming"))
    pcs = [e for e in ce.extract_events(s) if e["type"] == "penalty_corner"]
    assert len(pcs) == 1
    assert pcs[0]["t"] >= 15.0


def test_commentary_event_timestamp_uses_word_timing():
    s = segs((100.0, "Oh that was a great quick shot and a great save perfectly played"))
    ev = {e["type"]: e for e in ce.extract_events(s)}
    # "shot" is the 7th word (index 6), "save" the 11th (index 10), 0.4 s per word
    assert ev["shot"]["t"] == pytest.approx(100.0 + 6 * 0.4)
    assert ev["save"]["t"] == pytest.approx(100.0 + 10 * 0.4)
    assert ev["save"]["phrase"].lower() == "save"


def test_commentary_player_guess():
    s = segs((10.0, "Goal by Sarah assisted by Megan"))
    ev = [e for e in ce.extract_events(s) if e["type"] == "goal"][0]
    assert ev["player_guess"] == "Sarah"
    assert ev["assist_guess"] == "Megan"


def test_clean_text_strips_non_ascii():
    assert ce.clean_text("Nice\u200c play \u570b here") == "Nice play here"


def test_commentary_presence_threshold():
    assert not ce.commentary_is_present([])
    assert not ce.commentary_is_present(segs((0.0, "Thank you.")))
    assert ce.commentary_is_present(segs((0.0, " ".join(["play"] * 30))))


def test_alignment_window_and_context():
    goals = [{"type": "goal", "t": 100.0, "team": "AAA"}]
    events = [
        {"type": "penalty_corner", "t": 70.0, "phrase": "penalty corner", "snippet": "penalty corner", "player_guess": None},
        {"type": "goal", "t": 85.0, "phrase": "scores", "snippet": "Sarah scores", "player_guess": "Sarah", "assist_guess": None},
        {"type": "assist", "t": 112.0, "phrase": "assist", "snippet": "assist from Megan", "player_guess": "Megan"},
        {"type": "goal", "t": 140.0, "phrase": "goal", "snippet": "too late", "player_guess": "Other"},
        {"type": "save", "t": 79.0, "phrase": "save", "snippet": "too early", "player_guess": None},
    ]
    a = ce.align_goals(goals, events)[0]
    assert a["window"] == [80.0, 115.0]
    kinds = sorted(e["type"] for e in a["commentary_events_in_window"])
    assert kinds == ["assist", "goal"]
    assert a["commentary_confirmed"] is True
    assert a["probable_scorer"] == "Sarah"
    assert a["probable_assister"] == "Megan"
    assert a["penalty_corner_context"] is True


def test_alignment_window_edges_inclusive():
    goals = [{"type": "goal", "t": 50.0, "team": "BBB"}]
    events = [
        {"type": "shot", "t": 30.0, "phrase": "shot", "snippet": "", "player_guess": None},
        {"type": "save", "t": 65.0, "phrase": "save", "snippet": "", "player_guess": None},
        {"type": "shot", "t": 29.9, "phrase": "shot", "snippet": "", "player_guess": None},
        {"type": "save", "t": 65.1, "phrase": "save", "snippet": "", "player_guess": None},
    ]
    a = ce.align_goals(goals, events)[0]
    assert [e["t"] for e in a["commentary_events_in_window"]] == [30.0, 65.0]
    assert a["commentary_confirmed"] is False
    assert a["probable_scorer"] is None


def test_pc_outcomes_follow_scoreboard():
    events = [{"type": "penalty_corner", "t": 60.0, "snippet": "pc"},
              {"type": "penalty_corner", "t": 200.0, "snippet": "pc"}]
    goals = [{"t": 90.0}]
    out = ce.link_pc_outcomes(events, goals, scoreboard_present=True)
    assert [o["goal_followed"] for o in out] == [True, False]
    out2 = ce.link_pc_outcomes(events, [], scoreboard_present=False)
    assert [o["goal_followed"] for o in out2] == [None, None]


# ---------------------------------------------------------------------------
# Negated, intended and hypothetical goal phrasing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "No! Oh, what a goal. It's blocked by the goal. Still open. Ball's still in play here.",
    "Oh, what a goal. It's blocked by the goal.",
    "What a goal! Oh no, it's saved.",
    "Goal! No, it's disallowed.",
    "And she scores? No, wide.",
    "That was almost a goal.",
    "No goal.",
    "They thought it was a goal but it was waved off.",
    "She scores, but the goal is ruled out.",
])
def test_negated_goal_calls_filtered(text):
    assert [e for e in ce.extract_events(segs((5.0, text))) if e["type"] == "goal"] == []


def test_negated_goal_call_split_across_segments():
    s = segs((5.0, "Oh, what a goal."), (7.0, "It's blocked by the goal."))
    assert [e for e in ce.extract_events(s) if e["type"] == "goal"] == []


@pytest.mark.parametrize("text", [
    "So with 6 minutes left in the half, we are looking to score our fourth goal.",
    "We'll look to get our fourth goal if this corner is successful.",
    "They are trying to score here.",
    "That was nearly a goal.",
])
def test_intent_and_hypothetical_goal_mentions_filtered(text):
    assert [e for e in ce.extract_events(segs((5.0, text))) if e["type"] == "goal"] == []


@pytest.mark.parametrize("text", [
    "And it's a goal for the home side",
    "And she scores!",
    "What a goal! The keeper had no chance.",
    "It's a goal. What a strike.",
    "Goal by Alex assisted by Sam",
])
def test_real_goal_calls_still_detected(text):
    assert [e for e in ce.extract_events(segs((5.0, text))) if e["type"] == "goal"]


def test_scorer_from_with_the_goal_phrasing():
    s = segs((10.0, "Number four, goal for the home side, and I believe that was Alex with the goal."))
    ev = ce._dedupe(ce.extract_events(s))
    goals = [e for e in ev if e["type"] == "goal"]
    assert goals and all(e["player_guess"] == "Alex" for e in goals)


def test_number_word_is_not_a_player_guess():
    s = segs((10.0, "Number four, goal for the home side."))
    ev = [e for e in ce.extract_events(s) if e["type"] == "goal"]
    assert ev and ev[0]["player_guess"] is None


def test_dedupe_keeps_name_from_repeated_call():
    events = [
        {"type": "goal", "t": 10.0, "player_guess": None, "assist_guess": None},
        {"type": "goal", "t": 12.0, "player_guess": "Alex", "assist_guess": None},
    ]
    out = ce._dedupe(events)
    assert len(out) == 1 and out[0]["player_guess"] == "Alex"


# ---------------------------------------------------------------------------
# Spoken scorelines
# ---------------------------------------------------------------------------

def test_extract_score_mentions():
    s = segs(
        (10.0, "3 0 Home do need to update the score."),
        (20.0, "4-0 Home, three minutes left."),
        (30.0, "five zero is that correct"),
        (40.0, "4.30 that makes sense"),
        (50.0, "She sends it to the 20"),
    )
    ms = ce.extract_score_mentions(s)
    assert [m["scores"] for m in ms] == [[0, 3], [0, 4]]


def test_alignment_confirmed_by_spoken_score():
    goals = [{"type": "goal", "t": 62.0, "team": "BBB", "score_before": [0, 2], "score_after": [0, 3]}]
    mentions = [{"t": 52.2, "scores": [0, 3], "snippet": "3 0 BBB"},
                {"t": 55.0, "scores": [1, 1], "snippet": "1 1"}]
    a = ce.align_goals(goals, [], score_mentions=mentions)[0]
    assert a["commentary_confirmed"] is True
    assert a["confirmed_by"] == "spoken score"
    assert len(a["score_mentions_in_window"]) == 1
    b = ce.align_goals(goals, [])[0]
    assert b["commentary_confirmed"] is False and b["confirmed_by"] is None


# ---------------------------------------------------------------------------
# Missing or silent audio
# ---------------------------------------------------------------------------

def _write_clip(path, audio):
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not available")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
           "color=c=green:s=320x240:r=10:d=2"]
    if audio == "silent":
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-shortest", "-c:a", "aac"]
    cmd += ["-c:v", "mpeg4", str(path)]
    subprocess.run(cmd, check=True, capture_output=True)


def test_no_audio_stream_is_handled_cleanly(tmp_path):
    clip = tmp_path / "no_audio.mp4"
    _write_clip(clip, audio=None)
    assert ce.has_audio_stream(str(clip)) is False
    res = ce.run_commentary(str(clip))
    assert res["audio_present"] is False
    assert res["commentary_present"] is False
    assert res["events"] == []
    assert res["reason"] == "no audio stream"


def test_silent_audio_track_gives_no_commentary_events(tmp_path):
    clip = tmp_path / "silent_track.mp4"
    _write_clip(clip, audio="silent")
    assert ce.has_audio_stream(str(clip)) is True
    levels = ce.extract_audio(str(clip), str(tmp_path / "a.wav"))
    assert levels["rms_dbfs"] is None
    assert ce.audio_is_silent(levels) is True
    res = ce.run_commentary(str(clip))
    assert res["audio_present"] is True
    assert res["audio_silent"] is True
    assert res["commentary_present"] is False
    assert res["events"] == []
    assert res["reason"] == "audio stream present but silent"


# ---------------------------------------------------------------------------
# Clock readings vs spoken scores, repeated scorelines, same-goal mentions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "7-18 left in the second, and play restarts.",
    "Four minutes, 4-30 left in the second.",
    "With 12-05 on the clock they win a corner.",
    "3-20 to go in the half.",
    "16-2 somehow",
    "Clock shows 5-30 now.",
])
def test_clock_readings_are_not_spoken_scores(text):
    assert ce.extract_score_mentions(segs((5.0, text))) == []


def test_clock_reading_does_not_hide_real_score_in_same_sentence():
    ms = ce.extract_score_mentions(segs((5.0, "7-18 left in the second, 3-0, Team B.")))
    assert [m["scores"] for m in ms] == [[0, 3]]


def test_score_followed_by_time_remark_is_kept():
    ms = ce.extract_score_mentions(segs((5.0, "4-0 Team B, three minutes left.")))
    assert [m["scores"] for m in ms] == [[0, 4]]


def test_repeated_spoken_scores_are_deduplicated():
    ms = ce.extract_score_mentions(segs(
        (10.0, "Goal for Team B, that was Player 1 with the goal 4-0 Team B"),
        (22.0, "4-0 Team B"),
        (24.0, "4-0 Team B"),
    ))
    assert len(ms) == 1
    assert ms[0]["scores"] == [0, 4] and 10.0 <= ms[0]["t"] < 22.0
    assert ms[0]["repeats"] == 2


def test_same_score_far_apart_is_kept_twice():
    ms = ce.extract_score_mentions(segs((10.0, "1-1 Team A"), (90.0, "1-1 Team A")))
    assert len(ms) == 2


def _goal_event(t, segment_start, player=None, phrase="goal"):
    return {"type": "goal", "t": t, "phrase": phrase, "segment_start": segment_start,
            "player_guess": player, "assist_guess": None}


def test_two_goal_mentions_in_same_segment_merge():
    events = [_goal_event(308.8, 308.8, phrase="Goal"),
              _goal_event(314.8, 308.8, player="Player 1")]
    out = ce._dedupe(events)
    assert len(out) == 1
    assert out[0]["t"] == 308.8 and out[0]["repeats"] == 1
    assert out[0]["player_guess"] == "Player 1"


def test_goal_mentions_in_different_segments_beyond_gap_stay_separate():
    events = [_goal_event(100.0, 99.0), _goal_event(106.0, 105.0)]
    assert len(ce._dedupe(events)) == 2


def test_goal_back_reference_across_segments_merges():
    raw = ce.extract_events(segs(
        (308.92, "goal for Team B"),
        (312.3, "And I believe that was Player 1 with the goal four zero Team B"),
    ))
    assert [e.get("referential", False) for e in raw if e["type"] == "goal"] == [False, True]
    out = [e for e in ce._dedupe(raw) if e["type"] == "goal"]
    assert len(out) == 1 and out[0]["repeats"] == 1
    assert out[0]["player_guess"] == "Player"
    assert "referential" not in out[0]


def test_lone_with_the_goal_mention_is_kept():
    raw = ce.extract_events(segs((50.0, "That was Player 1 with the goal.")))
    out = ce._dedupe(raw)
    assert len(out) == 1 and out[0]["type"] == "goal"


def test_location_phrase_by_the_goal_is_not_a_goal():
    ev = ce.extract_events(segs((300.0, "And it's a right by the goal")))
    assert not [e for e in ev if e["type"] == "goal"]
