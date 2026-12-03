"""Turn M1 feature outputs into the numeric rows M2 models consume.

Accepts either

* the M1 feature bundle (``ai-engine/fusion/feature_builder.py`` schema
  ``2a.1``: ``metadata``, ``scenes``, ``transcript_segments``), or
* a backend ``VideoFeatureSummary`` / ``ScriptFeatureSummary`` object
  (attribute access) or an equivalent dict,

and produces:

* :func:`quality_features` — one row for :class:`QualityModel`,
* :func:`retention_windows` — fixed-length windows for :class:`RetentionModel`,
* :func:`script_windows` — the same for script-only "early check" analysis.

The text helpers here (tokenising, content words, hook detection) are shared
by the intelligence modules so every module reads text the same way.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

STOPWORDS = frozenset(
    """a an and are as at be but by for from has have how i if in into is it its
    just me my of on or our so than that the their them then there these they this
    to too up was we were what when where which who why will with you your
    about all also can do does did get got like not now out over very""".split()
)

_HOOK_PATTERNS = re.compile(
    r"(\?|\bwhat if\b|\bhere'?s\b|\bsecret\b|\bnobody\b|\bmistake\b|\bwhy\b|"
    r"\bimagine\b|\bwatch\b|\bbut\b|\bhow\b|\bstop\b|\b\d+\b)",
    re.IGNORECASE,
)
_GREETING = re.compile(r"^\s*(hi|hey|hello|what'?s up|welcome( back)?|namaste)\b", re.IGNORECASE)


# -- generic access ---------------------------------------------------------
def field(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a mapping or an object; tolerant of both contract styles."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


# -- text helpers -----------------------------------------------------------
def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9ऀ-ॿ']+", (text or "").lower())


def content_words(text: str) -> set[str]:
    return {t for t in tokens(text) if t not in STOPWORDS and len(t) > 2}


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def has_hook_line(text: str) -> bool:
    return bool(_HOOK_PATTERNS.search(text or ""))


def starts_with_greeting(text: str) -> bool:
    return bool(_GREETING.search(text or ""))


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


# -- M1 bundle adapter --------------------------------------------------------
def bundle_to_summary(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten an M1 feature bundle (schema 2a.1) into summary-style fields."""
    meta: dict[str, Any] = {}
    for key, value in (bundle.get("metadata") or {}).items():
        if isinstance(value, Mapping):
            meta.update(value)
        else:
            meta[key] = value

    def pick(*names: str, default: Any = None) -> Any:
        for n in names:
            if meta.get(n) is not None:
                return meta[n]
        return default

    segments = list(bundle.get("transcript_segments") or [])
    scenes = list(bundle.get("scenes") or [])
    duration = float(
        pick("duration_seconds", "duration_s", "duration", default=0.0)
        or (max((float(s.get("end_seconds", 0)) for s in segments), default=0.0))
    )
    return {
        "duration_seconds": duration,
        "width": int(pick("width", default=0) or 0),
        "height": int(pick("height", default=0) or 0),
        "fps": float(pick("fps", "frame_rate", default=0.0) or 0.0),
        "has_audio": bool(pick("has_audio", default=bool(segments))),
        "window_seconds": 10,
        "transcript_segments": segments,
        "scenes": scenes,
    }


# -- quality row ------------------------------------------------------------------
def quality_features(summary: Any) -> dict[str, float | None]:
    motion = list(field(summary, "visual_motion_windows", []) or [])
    noise = field(summary, "audio_noise")
    return {
        "resolution_height": float(field(summary, "height", 0) or 0) or None,
        "has_audio": 1.0 if field(summary, "has_audio", False) else 0.0,
        "audio_noise": float(noise) if noise is not None else None,
        "silence_ratio": float(field(summary, "silence_ratio", 0.0) or 0.0),
        "static_stretch_count": float(len(field(summary, "static_stretch_windows", []) or [])),
        "avg_motion": (sum(motion) / len(motion)) if motion else None,
        "fps": float(field(summary, "fps", 0.0) or 0.0) or None,
    }


# -- retention windows ----------------------------------------------------------
def _text_in(
    segments: Sequence[Mapping[str, Any]], start: float, end: float
) -> tuple[str, float, frozenset[int]]:
    """Transcript text overlapping [start, end), the spoken share, and segment ids."""
    parts: list[str] = []
    ids: set[int] = set()
    spoken = 0.0
    for idx, seg in enumerate(segments):
        s0 = float(seg.get("start_seconds", seg.get("start", 0.0)))
        s1 = float(seg.get("end_seconds", seg.get("end", s0)))
        overlap = min(end, s1) - max(start, s0)
        if overlap > 0:
            spoken += overlap
            parts.append(str(seg.get("text", "")))
            ids.add(int(seg.get("segment_index", idx)))
    length = max(1e-9, end - start)
    return " ".join(parts), min(1.0, spoken / length), frozenset(ids)


def retention_windows(
    summary: Any,
    *,
    title: str | None = None,
    window_seconds: float | None = None,
) -> list[dict[str, Any]]:
    """Cut a video into windows carrying :class:`RetentionModel` features.

    Works with whatever signals are present: motion/RMS windows from the
    backend summary, and/or scenes and transcript segments from the M1 bundle.
    Missing signals stay neutral rather than being guessed.
    """
    duration = float(field(summary, "duration_seconds", 0.0) or 0.0)
    if duration <= 0:
        return []
    win = float(window_seconds or field(summary, "window_seconds", 10) or 10)
    motion = list(field(summary, "visual_motion_windows", []) or [])
    rms = list(field(summary, "audio_rms_windows", []) or [])
    static = [tuple(w) for w in (field(summary, "static_stretch_windows", []) or [])]
    segments = list(field(summary, "transcript_segments", []) or [])
    scenes = list(field(summary, "scenes", []) or [])
    scene_times = [float(s.get("timestamp_seconds", 0.0)) for s in scenes]
    rms_median = statistics.median(rms) if rms else 0.0
    title_words = content_words(title or "")
    outro_start = duration - max(15.0, 0.08 * duration)

    windows: list[dict[str, Any]] = []
    # (segment ids, words) of earlier windows: a long segment spanning several
    # windows must not count as the video repeating itself.
    seen: list[tuple[frozenset[int], set[str]]] = []
    # Vocabulary of the windows that address the title's promise; a window
    # sharing nothing with it (or the title) after the promise is a tangent.
    topic_vocab: set[str] = set()
    promise_seen = False
    n = int(-(-duration // win))  # ceil
    for i in range(n):
        start = i * win
        end = min(duration, start + win)
        mid = (start + end) / 2.0
        text, spoken_share, seg_ids = _text_in(segments, start, end)
        words = content_words(text)
        row: dict[str, Any] = {
            "start_s": round(start, 3),
            "end_s": round(end, 3),
            "text": text,
            "is_intro": 1.0 if start < 15.0 else 0.0,
            "is_outro": 1.0 if start >= outro_start and duration > 45 else 0.0,
            "has_hook_line": 1.0 if text and has_hook_line(text) else 0.0,
        }
        m = motion[i] if i < len(motion) else None
        is_static = any(s0 <= mid <= s1 for s0, s1 in static)
        if m is not None or static:
            row["static_visual"] = 1.0 if is_static or (m is not None and m < 0.01) else 0.0
        if scene_times or motion:
            cuts = sum(1 for t in scene_times if start <= t < end)
            row["scene_cut_rate"] = cuts / max(1e-9, end - start) if scene_times else None
        r = rms[i] if i < len(rms) else None
        if r is not None:
            row["low_audio_energy"] = (
                1.0 if (r < 0.015 or (rms_median and r < 0.4 * rms_median)) else 0.0
            )
            row["silence_share"] = 1.0 if r < 0.01 else 0.0
        if segments:
            row["silence_share"] = round(1.0 - spoken_share, 3)
            repeated = any(
                not (seg_ids & prev_ids) and jaccard(words, prev_words) >= 0.5
                for prev_ids, prev_words in seen
            )
            row["repetition"] = 1.0 if words and repeated else 0.0
            if title_words and words & title_words:
                promise_seen = True
                topic_vocab |= words
                row["off_topic"] = 0.0
            elif promise_seen and len(words) >= 6:
                row["off_topic"] = 0.0 if words & topic_vocab else 1.0
            else:
                row["off_topic"] = 0.0
            if words:
                seen.append((seg_ids, words))
        windows.append(row)
    return windows


def script_windows(
    script: str,
    *,
    title: str | None = None,
    words_per_minute: float = 150.0,
    window_seconds: float = 10.0,
) -> tuple[list[dict[str, Any]], float]:
    """Estimate timing for a script and return (windows, estimated duration).

    Each sentence becomes a pseudo transcript segment timed by speaking rate,
    then :func:`retention_windows` does the rest. Visual signals are absent
    for scripts, so those features stay neutral.
    """
    segments: list[dict[str, Any]] = []
    t = 0.0
    for idx, sentence in enumerate(split_sentences(script)):
        dur = max(0.8, len(tokens(sentence)) / words_per_minute * 60.0)
        segments.append(
            {"segment_index": idx, "start_seconds": t, "end_seconds": t + dur, "text": sentence}
        )
        t += dur
    summary = {
        "duration_seconds": t,
        "window_seconds": window_seconds,
        "transcript_segments": segments,
    }
    return retention_windows(summary, title=title), t


def to_matrix(rows: Sequence[Mapping[str, Any]], names: Sequence[str]) -> list[list[float]]:
    """Dense matrix view (missing -> 0.0) for external learners."""
    return [[float(r.get(n) or 0.0) for n in names] for r in rows]
