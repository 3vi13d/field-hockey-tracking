"""Local commentary transcription and event extraction for field hockey film.

Extracts mono 16 kHz audio with ffmpeg, transcribes it with faster-whisper on
CPU (int8), and pulls structured match events (goals, assists, penalty corners,
saves, defensive saves, cards, shots) out of the timestamped transcript. Goal
events from the scoreboard are aligned with commentary inside a time window so
probable scorer, assister and penalty-corner context can be attached.

Everything runs locally. No audio or transcript is sent to an external service.

Optional dependencies: faster-whisper, plus ffmpeg on the PATH for audio extraction.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EVENT_TYPES = (
    "goal", "assist", "penalty_corner", "save", "defensive_save",
    "green_card", "yellow_card", "red_card", "shot",
)

# Ordered: earlier patterns win when several match the same span of words.
PATTERNS: List[Tuple[str, str]] = [
    ("penalty_corner", r"\bpenalty corners?\b|\bshort corners?\b|\bp\. ?c\.s?\b|\bpcs\b"),
    ("defensive_save", r"\bdefensive saves?\b|\b(?:saved|cleared|blocked|kicked) (?:it |that )?off the (?:goal ?)?line\b|\boff the line\b|\bline save\b"),
    ("green_card", r"\bgreen cards?\b"),
    ("yellow_card", r"\byellow cards?\b"),
    ("red_card", r"\bred cards?\b"),
    ("assist", r"\bassist(?:s|ed)?\b"),
    ("save", r"\bsaves?\b|\bsaved\b|\bsaving\b|\bgoalkeep(?:er)? saves?\b"),
    ("goal", r"\bgoals?\b|\bscores?\b|\bscored\b|\bscoring\b"),
    ("shot", r"\bshots?\b|\bshoots\b|\bstrike on goal\b|\bgoes wide\b|\bwide right\b|\bwide left\b"),
]
COMPILED = [(name, re.compile(pat, re.IGNORECASE)) for name, pat in PATTERNS]

# Phrases where "goal" or "score" does not describe a goal being scored.
GOAL_FALSE_POSITIVE = re.compile(
    r"goal ?(?:keeper|ie|mouth|line|post|posts|cage|area|side|kick)|"
    r"\b(?:nose|eye) for the goal\b|"
    r"\b(?:at|toward|towards|to|on|near|in front of|front of|into|around|top of|edge of) the goal\b|"
    r"\b(?:right|just|over|down|out|up)\s+by\s+the\s+goal\b|"
    r"\bgoal over to\b|\bthe goal over\b|"
    r"\b(?:shot|shots|shoot|shooting) on goal\b|\bon goal\b|"
    r"\bscoring (?:position|chance|opportunit(?:y|ies)|circle)\b|"
    r"\b(?:blocked|saved|stopped|cleared|deflected) by the goal\b|"
    r"\bgoal ?kick\b|"
    r"\b(?:give|given|giving) (?:and |a |n )?goal\b|"
    r"\bscoreboard\b|\bscore is\b|\bthe score\b|\bscoreline\b",
    re.IGNORECASE,
)
SAVE_FALSE_POSITIVE = re.compile(r"\bsave (?:time|it for|that for)\b", re.IGNORECASE)

# A goal or score mention that describes an intention, a near miss or a
# hypothetical, rather than a goal that was scored. Matched against the text
# just before the mention.
GOAL_INTENT_BEFORE = re.compile(
    r"\b(?:looking|look|looks|trying|try|tries|tried|hoping|hope|hopes|need|needs|needed|"
    r"want|wants|wanted|aiming|aim|aims|chance|opportunity)\s+(?:to\s+)?(?:\w+\s+){0,4}$|"
    r"\bgoing\s+to\s+(?:\w+\s+){0,3}$|"
    r"\b(?:almost|nearly|could\s+have|would\s+have|should\s+have|might\s+have|"
    r"thought\s+(?:it|that)\s+was|close\s+to)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)
# "... our fourth goal if this corner is successful"
GOAL_HYPOTHETICAL_AFTER = re.compile(r"^\W*(?:\w+\W+){0,3}if\b", re.IGNORECASE)
# A goal call reversed shortly afterwards, e.g. "What a goal. It's blocked."
# Checked from the mention to the end of the following sentence.
GOAL_NEGATED_AFTER = re.compile(
    r"\b(?:blocked|saved|denied|disallowed|ruled\s+out|waved\s+off|chalked\s+off|"
    r"overturned|no\s+goal|not\s+a\s+goal|goes\s+wide|went\s+wide|just\s+wide|wide\b|"
    r"(?:hits?|hit|off)\s+the\s+(?:post|crossbar))\b",
    re.IGNORECASE,
)
GOAL_NEGATED_BEFORE = re.compile(r"\b(?:no|not\s+a|never\s+a)\W*$", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?]\s+|[.!?]$")


def _goal_mention_negated(text: str, m_start: int, m_end: int,
                          next_text: str = "") -> bool:
    """True when a goal/score mention is an intention, near miss, hypothetical,
    or is reversed by a block, save, wide shot or disallowance nearby."""
    before = text[max(0, m_start - 60): m_start]
    if GOAL_INTENT_BEFORE.search(before) or GOAL_NEGATED_BEFORE.search(before):
        return True
    if GOAL_HYPOTHETICAL_AFTER.search(text[m_end: m_end + 60]):
        return True
    # Look ahead to the end of the sentence after the one containing the mention.
    tail = text[m_end:]
    ends = [m.end() for m in _SENTENCE_END.finditer(tail)]
    if len(ends) >= 2:
        lookahead = tail[: ends[1]]
    elif len(ends) == 1:
        rest = next_text or ""
        nxt = _SENTENCE_END.search(rest)
        lookahead = tail + " " + (rest[: nxt.end()] if nxt else rest)
    else:
        lookahead = tail + " " + (next_text or "")
    return bool(GOAL_NEGATED_AFTER.search(lookahead[:220]))


NAME_STOPWORDS = {
    "The", "A", "An", "And", "But", "So", "Oh", "Okay", "Ok", "All", "Alright", "Right", "Now", "That",
    "This", "It", "She", "He", "They", "We", "There", "Here", "Great", "Nice", "Good", "What", "Yes",
    "No", "Well", "Then", "Goal", "Score", "Scores", "Scored", "Assist", "Assisted", "By", "For",
    "From", "With", "Penalty", "Corner", "Save", "Saved", "Shot", "Green", "Yellow", "Red", "Card",
    "Another", "What", "Beautiful", "Perfect", "Huge", "Big", "Just", "Still", "Back", "Up", "In",
    "On", "To", "Of", "Is", "Was", "Has", "Have", "Gets", "Got", "I", "You", "Her", "His", "Their",
    "Given", "Give", "Giving", "It's", "Its", "Blocked", "Cleared", "Stopped",
    "Number", "Numbers", "Team", "Side", "Half", "Quarter",
    "First", "Second", "Third", "Fourth", "One", "Two", "Three", "Four", "Five", "Six",
    "Seven", "Eight", "Nine", "Ten", "Minute", "Minutes", "Left", "Wait", "Stand",
}


@dataclass
class Segment:
    start: float
    end: float
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    words: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "text": self.text.strip(),
            "avg_logprob": round(self.avg_logprob, 3),
            "no_speech_prob": round(self.no_speech_prob, 3),
        }


def clean_text(text: str) -> str:
    """Drop non-ASCII artefacts that small local models sometimes emit."""
    text = "".join(ch if ord(ch) < 128 else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def has_audio_stream(video_path: str) -> bool:
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe not found")
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=codec_type", "-of", "json", video_path],
        capture_output=True, text=True, check=False)
    try:
        return bool(json.loads(out.stdout or "{}").get("streams"))
    except json.JSONDecodeError:
        return False


def extract_audio(video_path: str, wav_path: str) -> dict:
    """Write mono 16 kHz PCM WAV locally with ffmpeg and return level stats."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", video_path, "-vn", "-ac", "1",
         "-ar", "16000", "-c:a", "pcm_s16le", wav_path],
        check=True, capture_output=True)
    audio = load_wav(wav_path)
    if audio.size == 0:
        return {"duration_s": 0.0, "rms_dbfs": None, "peak_dbfs": None}
    rms = float(np.sqrt(np.mean(np.square(audio))))
    peak = float(np.max(np.abs(audio)))
    to_db = lambda x: round(20.0 * np.log10(x), 1) if x > 0 else None
    return {"duration_s": round(audio.size / 16000.0, 2),
            "rms_dbfs": to_db(rms), "peak_dbfs": to_db(peak)}


SILENCE_PEAK_DBFS = -60.0


def audio_is_silent(levels: dict) -> bool:
    """True for a digital-silence or near-silent audio track."""
    peak = levels.get("peak_dbfs")
    return peak is None or peak < SILENCE_PEAK_DBFS


def load_wav(wav_path: str) -> np.ndarray:
    with wave.open(wav_path, "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError("expected mono 16-bit PCM WAV")
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_local(wav_path: str, model_name: str = "base.en",
                     model_dir: Optional[str] = None, cpu_threads: int = 8,
                     beam_size: int = 5) -> Tuple[List[Segment], dict]:
    """Transcribe with faster-whisper on CPU. Audio is passed as a numpy array
    so the module does not depend on the PyAV decoder version."""
    from faster_whisper import WhisperModel

    t0 = time.time()
    model = WhisperModel(model_name, device="cpu", compute_type="int8",
                         download_root=model_dir, cpu_threads=cpu_threads)
    load_s = time.time() - t0
    audio = load_wav(wav_path)
    t1 = time.time()
    seg_iter, info = model.transcribe(
        audio, language="en", beam_size=beam_size, vad_filter=True,
        word_timestamps=True, condition_on_previous_text=False)
    segments: List[Segment] = []
    for s in seg_iter:
        words = []
        for w in (s.words or []):
            words.append({"start": float(w.start), "end": float(w.end),
                          "word": clean_text(w.word), "prob": float(w.probability)})
        segments.append(Segment(float(s.start), float(s.end), clean_text(s.text),
                                float(s.avg_logprob), float(s.no_speech_prob), words))
    meta = {
        "engine": "faster-whisper",
        "model": model_name,
        "compute_type": "int8",
        "device": "cpu",
        "model_load_s": round(load_s, 2),
        "transcribe_s": round(time.time() - t1, 2),
        "duration_after_vad_s": round(float(getattr(info, "duration_after_vad", 0.0) or 0.0), 2),
    }
    return segments, meta


def speech_stats(segments: Sequence[Segment]) -> dict:
    words = sum(len(re.findall(r"[A-Za-z']+", s.text)) for s in segments)
    speech_s = sum(max(0.0, s.end - s.start) for s in segments)
    return {"segments": len(segments), "words": words, "speech_s": round(speech_s, 1)}


def commentary_is_present(segments: Sequence[Segment], min_words: int = 25) -> bool:
    return speech_stats(segments)["words"] >= min_words


# ---------------------------------------------------------------------------
# Event extraction
# ---------------------------------------------------------------------------

def _word_time(seg: Segment, char_pos: int) -> float:
    """Map a character offset in seg.text to a timestamp using word timings."""
    if not seg.words:
        return seg.start
    pos = 0
    text = seg.text
    for w in seg.words:
        token = w["word"].strip()
        if not token:
            continue
        idx = text.find(token, pos)
        if idx < 0:
            continue
        if idx + len(token) > char_pos:
            return w["start"]
        pos = idx + len(token)
    return seg.words[-1]["end"]


def _context(segments: Sequence[Segment], i: int, span: int = 1) -> str:
    lo, hi = max(0, i - span), min(len(segments), i + span + 1)
    return " ".join(s.text.strip() for s in segments[lo:hi]).strip()


def _is_name(token: str) -> bool:
    tok = token.strip("'")
    if len(tok) < 2 or not tok[0].isupper():
        return False
    if not re.fullmatch(r"[A-Z][a-z'\-]+", tok):
        return False
    return tok not in NAME_STOPWORDS


def _tokens_with_pos(text: str) -> List[Tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[A-Za-z][A-Za-z'\-]*", text)]


def guess_people(event_type: str, text: str, m_start: int, m_end: int) -> dict:
    """Best-effort scorer / assister guess from capitalised names near the phrase."""
    toks = _tokens_with_pos(text)
    before = [t for t in toks if t[2] <= m_start]
    after = [t for t in toks if t[1] >= m_end]
    phrase = text[m_start:m_end].lower()
    out: Dict[str, Optional[str]] = {"player": None, "assist": None}

    def last_name(seq):
        for tok, _, _ in reversed(seq[-4:]):
            if _is_name(tok):
                return tok
        return None

    def name_after_by(seq):
        for j, (tok, _, _) in enumerate(seq[:4]):
            if tok.lower() in ("by", "from"):
                for tok2, _, _ in seq[j + 1:j + 3]:
                    if _is_name(tok2):
                        return tok2
        return None

    if event_type in ("goal", "save", "defensive_save", "shot", "penalty_corner"):
        out["player"] = name_after_by(after) or last_name(before)
    if event_type in ("green_card", "yellow_card", "red_card"):
        out["player"] = name_after_by(after) or last_name(before)
    if event_type == "assist":
        out["player"] = name_after_by(after) or last_name(before)
    if event_type == "goal":
        # "X scores ... assisted by Y" or "assist from Y"
        m = re.search(r"assist(?:ed)?(?: by| from)? ([A-Z][a-z'\-]+)", text)
        if m and _is_name(m.group(1)):
            out["assist"] = m.group(1)
        # "that was X with the goal" / "X with the goal" names the scorer
        # explicitly, so it beats a capitalised word before the phrase.
        m = re.search(r"\b([A-Z][a-z'\-]+)\s+(?:with|gets|got|scores|scored)\s+the\s+goal\b", text)
        if not m:
            m = re.search(r"\b(?:that|it)\s+was\s+([A-Z][a-z'\-]+)\b", text)
        if m and _is_name(m.group(1)):
            out["player"] = m.group(1)
    return out


# "with the goal" / "scored the goal" points back to a goal already called,
# e.g. "Goal for Team B, and I believe that was Player 1 with the goal".
_GOAL_REFERENTIAL_BEFORE = re.compile(r"\bwith\s+the\s+$", re.IGNORECASE)


def extract_events(segments: Sequence[Segment]) -> List[dict]:
    events: List[dict] = []
    for i, seg in enumerate(segments):
        text = seg.text
        taken: List[Tuple[int, int]] = []
        found: List[Tuple[int, int, str, str]] = []
        for etype, rx in COMPILED:
            for m in rx.finditer(text):
                if any(not (m.end() <= a or m.start() >= b) for a, b in taken):
                    continue
                window = text[max(0, m.start() - 25): min(len(text), m.end() + 20)]
                if etype == "goal" and GOAL_FALSE_POSITIVE.search(window):
                    continue
                if etype == "goal":
                    next_text = segments[i + 1].text if i + 1 < len(segments) else ""
                    if _goal_mention_negated(text, m.start(), m.end(), next_text):
                        continue
                if etype == "save" and SAVE_FALSE_POSITIVE.search(window):
                    continue
                taken.append((m.start(), m.end()))
                found.append((m.start(), m.end(), etype, m.group(0)))
        for m_start, m_end, etype, phrase in sorted(found):
            people = guess_people(etype, text, m_start, m_end)
            referential = etype == "goal" and bool(
                _GOAL_REFERENTIAL_BEFORE.search(text[max(0, m_start - 20):m_start]))
            events.append({
                **({"referential": True} if referential else {}),
                "type": etype,
                "t": round(_word_time(seg, m_start), 2),
                "phrase": phrase,
                "segment_start": round(seg.start, 2),
                "segment_end": round(seg.end, 2),
                "snippet": text.strip(),
                "context": _context(segments, i),
                "player_guess": people["player"],
                "assist_guess": people["assist"],
                "source": "commentary",
            })
    events.sort(key=lambda e: e["t"])
    return events


_NUM_WORDS = {"zero": 0, "nil": 0, "nothing": 0, "one": 1, "two": 2, "three": 3,
              "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
_NUM = r"(\d{1,2}|zero|nil|nothing|one|two|three|four|five|six|seven|eight|nine)"
# Spoken scorelines: "4-0", "4 0 Home", "five zero". Two bare numbers only
# count when a capitalised team word follows, so clock readings are not scores.
_SCORE_DASH = re.compile(r"\b" + _NUM + r"\s*-\s*" + _NUM + r"\b", re.IGNORECASE)
_SCORE_SPACE = re.compile(r"\b" + _NUM + r"\s+" + _NUM + r"(?=\s+[A-Z])")


def _num(tok: str) -> int:
    tok = tok.lower()
    return int(tok) if tok.isdigit() else _NUM_WORDS[tok]


# Highest score either side is realistically expected to reach in a match.
MAX_REALISTIC_SCORE = 15
# Clock or time context right after a number pair, e.g. "7-18 left in the
# second", "4 to 30 remaining", "12-05 on the clock", "3-20 to go".
_CLOCK_AFTER = re.compile(
    r"^[\s,]*(?:left|remaining|to\s+go|to\s+play|gone|elapsed|on\s+the\s+clock|"
    r"mark|minutes?\s+(?:left|remaining|to\s+go)|(?:in)?to\s+the\s+(?:first|second|half)|"
    r"in\s+the\s+(?:first|second|third|fourth))",
    re.IGNORECASE,
)
# Clock context right before a number pair, e.g. "with 7-18", "clock shows 5-30".
_CLOCK_BEFORE = re.compile(
    r"(?:with|clock|time|timer|shows?|showing|at)\s*$",
    re.IGNORECASE,
)


def _is_clock_reading(text: str, start: int, end: int, a: int, b: int) -> bool:
    """True when a number pair is a clock or time reading rather than a score."""
    if a > MAX_REALISTIC_SCORE or b > MAX_REALISTIC_SCORE:
        return True
    if _CLOCK_AFTER.search(text[end:end + 30]):
        return True
    # Words such as "with" or "at" before a pair only signal a clock when one
    # side is above 9, so real scores such as "with 3-0 up" are kept.
    before = text[max(0, start - 16):start]
    if _CLOCK_BEFORE.search(before) and (a > 9 or b > 9):
        return True
    return False


def extract_score_mentions(segments: Sequence[Segment]) -> List[dict]:
    """Find spoken scorelines in the transcript (order-independent pairs).

    Clock-style readings are skipped: pairs where either number is above a
    realistic score, or pairs directly followed or preceded by clock words.
    Repeated announcements of the same scoreline are collapsed.
    """
    out: List[dict] = []
    for seg in segments:
        text = seg.text
        spans: List[Tuple[int, int]] = []
        for rx in (_SCORE_DASH, _SCORE_SPACE):
            for m in rx.finditer(text):
                if any(not (m.end() <= a or m.start() >= b) for a, b in spans):
                    continue
                spans.append((m.start(), m.end()))
                if _is_clock_reading(text, m.start(), m.end(),
                                     _num(m.group(1)), _num(m.group(2))):
                    continue
                out.append({
                    "t": round(_word_time(seg, m.start()), 2),
                    "scores": sorted([_num(m.group(1)), _num(m.group(2))]),
                    "snippet": text.strip(),
                })
    out.sort(key=lambda e: e["t"])
    return _dedupe_score_mentions(out)


def _dedupe_score_mentions(mentions: List[dict], gap_s: float = 30.0) -> List[dict]:
    """Collapse repeats of the same spoken scoreline within gap_s."""
    out: List[dict] = []
    for m in mentions:
        prev = next((o for o in reversed(out) if o["scores"] == m["scores"]), None)
        if prev is not None and m["t"] - prev.get("_last_t", prev["t"]) <= gap_s:
            prev["repeats"] = prev.get("repeats", 0) + 1
            prev["_last_t"] = m["t"]
            continue
        out.append(dict(m))
    for o in out:
        o.pop("_last_t", None)
    return out


def _dedupe(events: List[dict], gap_s: float = 4.0, back_reference_s: float = 15.0) -> List[dict]:
    """Merge repeats of the same event type spoken within a few seconds."""
    out: List[dict] = []
    for e in events:
        # The same call repeated shortly after, or a second mention of the
        # same goal later in the same transcript segment (e.g. "Goal for ...
        # that was Player 1 with the goal"), is one event.
        same_goal_segment = (
            out and out[-1]["type"] == "goal" and e["type"] == "goal"
            and e.get("segment_start") is not None
            and out[-1].get("segment_start") == e.get("segment_start")
        )
        # A back-reference such as "that was Player 1 with the goal" belongs
        # to the goal call shortly before it, even across transcript segments.
        back_reference = (
            out and out[-1]["type"] == "goal" and e["type"] == "goal"
            and e.get("referential")
            and e["t"] - out[-1]["t"] <= back_reference_s
        )
        if out and out[-1]["type"] == e["type"] and (
                e["t"] - out[-1]["t"] <= gap_s or same_goal_segment or back_reference):
            out[-1].setdefault("repeats", 0)
            out[-1]["repeats"] += 1
            # Keep a name found in the repeated call if the first had none.
            for k in ("player_guess", "assist_guess"):
                if not out[-1].get(k) and e.get(k):
                    out[-1][k] = e[k]
            continue
        out.append(dict(e))
    for o in out:
        o.pop("referential", None)
    return out


# ---------------------------------------------------------------------------
# Alignment with scoreboard goals
# ---------------------------------------------------------------------------

def align_goals(scoreboard_goals: Sequence[dict], commentary_events: Sequence[dict],
                before_s: float = 20.0, after_s: float = 15.0,
                pc_lookback_s: float = 45.0,
                score_mentions: Optional[Sequence[dict]] = None) -> List[dict]:
    """Attach commentary context to each scoreboard goal.

    A commentary event at time t is in the window of a goal at T when
    T - before_s <= t <= T + after_s. Penalty corners are also checked
    further back (pc_lookback_s) to flag a likely penalty-corner goal.
    """
    aligned = []
    for g in scoreboard_goals:
        T = float(g["t"])
        in_window = [e for e in commentary_events if T - before_s <= e["t"] <= T + after_s]
        goal_calls = [e for e in in_window if e["type"] == "goal"]
        assists = [e for e in in_window if e["type"] == "assist"]
        pcs = [e for e in commentary_events
               if e["type"] == "penalty_corner" and T - pc_lookback_s <= e["t"] <= T + after_s]
        scorer = None
        for e in goal_calls:
            if e.get("player_guess"):
                scorer = e["player_guess"]
                break
        assister = None
        for e in assists + goal_calls:
            cand = e.get("player_guess") if e["type"] == "assist" else e.get("assist_guess")
            if cand:
                assister = cand
                break
        # A spoken scoreline that matches the score after this goal, read in
        # either order, also confirms the goal (commentators often announce
        # the new score without saying "goal").
        mentions = []
        if score_mentions and g.get("score_after") and None not in g.get("score_after"):
            want = sorted(int(x) for x in g["score_after"])
            mentions = [m for m in score_mentions
                        if T - before_s <= m["t"] <= T + after_s and list(m["scores"]) == want]
        aligned.append({
            **g,
            "window": [round(T - before_s, 2), round(T + after_s, 2)],
            "commentary_confirmed": bool(goal_calls) or bool(mentions),
            "confirmed_by": ("goal call" if goal_calls else
                             "spoken score" if mentions else None),
            "score_mentions_in_window": mentions,
            "probable_scorer": scorer,
            "probable_assister": assister,
            "penalty_corner_context": bool(pcs),
            "commentary_events_in_window": [
                {k: e[k] for k in ("type", "t", "phrase", "snippet", "player_guess")}
                for e in in_window
            ],
        })
    return aligned


def link_pc_outcomes(commentary_events: Sequence[dict], scoreboard_goals: Sequence[dict],
                     scoreboard_present: bool, window_s: float = 45.0) -> List[dict]:
    """For each commentary penalty corner, mark whether a scoreboard goal
    followed within window_s. Outcome is unknown without a scoreboard."""
    pcs = [e for e in commentary_events if e["type"] == "penalty_corner"]
    out = []
    for pc in pcs:
        rec = {"t": pc["t"], "snippet": pc["snippet"]}
        if not scoreboard_present:
            rec["goal_followed"] = None
        else:
            rec["goal_followed"] = any(pc["t"] <= float(g["t"]) <= pc["t"] + window_s
                                       for g in scoreboard_goals)
        out.append(rec)
    return out


def run_commentary(video_path: str, model_name: str = "base.en",
                   model_dir: Optional[str] = None, cpu_threads: int = 8,
                   work_dir: Optional[str] = None) -> dict:
    """Full local commentary pass for one video."""
    t0 = time.time()
    result: dict = {"audio_present": False, "commentary_present": False}
    if not has_audio_stream(video_path):
        result["reason"] = "no audio stream"
        result["runtime_s"] = round(time.time() - t0, 2)
        result["events"] = []
        result["segments"] = []
        return result
    tmp_dir = work_dir or tempfile.mkdtemp(prefix="commentary_")
    os.makedirs(tmp_dir, exist_ok=True)
    wav_path = os.path.join(tmp_dir, "audio_16k_mono.wav")
    try:
        levels = extract_audio(video_path, wav_path)
        result["audio_present"] = True
        result["audio"] = levels
        if audio_is_silent(levels):
            result.update({
                "audio_silent": True,
                "commentary_present": False,
                "reason": "audio stream present but silent",
                "events": [],
                "segments": [],
                "runtime_s": round(time.time() - t0, 2),
            })
            return result
        result["audio_silent"] = False
        segments, meta = transcribe_local(wav_path, model_name, model_dir, cpu_threads)
    finally:
        if work_dir is None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    stats = speech_stats(segments)
    present = commentary_is_present(segments)
    raw_events = extract_events(segments) if present else []
    events = _dedupe(raw_events)
    counts: Dict[str, int] = {k: 0 for k in EVENT_TYPES}
    for e in events:
        counts[e["type"]] += 1
    result.update({
        "commentary_present": present,
        "transcription": meta,
        "speech": stats,
        "segments": [s.to_dict() for s in segments],
        "events": events,
        "event_counts": counts,
        "runtime_s": round(time.time() - t0, 2),
    })
    if not present:
        result["reason"] = "audio stream present but little or no speech detected"
    return result
