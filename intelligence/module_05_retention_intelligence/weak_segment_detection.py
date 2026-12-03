"""Rule-based detection of weak stretches: slow intros, static visuals, dead air,
repetition, tangents and flat energy.

Complements the model: the model says *how likely* viewers leave, these
detectors name *what* is wrong with a stretch so the fix can be specific.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from intelligence.module_05_retention_intelligence.retention_explanations import explain
from ml_engine.features.training_feature_builder import (
    content_words,
    has_hook_line,
    starts_with_greeting,
)

#: Minimum length (seconds) for each kind to be worth reporting.
MIN_SECONDS = {
    "static": 20.0,
    "dead_air": 6.0,
    "tangent": 10.0,
    "low_energy": 20.0,
    "repetition": 5.0,
}
TARGET_INTRO_S = 15.0


@dataclass
class WeakSegment:
    kind: str
    start_s: float
    end_s: float
    severity: float  # 0-1
    reason: str = ""
    fix: str | None = None

    @property
    def length_s(self) -> float:
        return self.end_s - self.start_s

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _runs(
    windows: Sequence[Mapping[str, Any]], flag: str, threshold: float = 0.5
) -> list[tuple[float, float]]:
    runs: list[tuple[float, float]] = []
    start: float | None = None
    end = 0.0
    for w in windows:
        v = w.get(flag)
        on = v is not None and float(v) >= threshold
        if on and start is None:
            start = float(w["start_s"])
        if on:
            end = float(w["end_s"])
        if not on and start is not None:
            runs.append((start, end))
            start = None
    if start is not None:
        runs.append((start, end))
    return runs


def _intro(windows: Sequence[Mapping[str, Any]], title: str | None) -> list[WeakSegment]:
    out: list[WeakSegment] = []
    spoken = [w for w in windows if str(w.get("text") or "").strip()]
    if not spoken:
        return out
    if starts_with_greeting(str(spoken[0]["text"])):
        e = explain("greeting_intro", spoken[0]["start_s"], spoken[0]["end_s"])
        out.append(
            WeakSegment(
                "greeting_intro",
                float(spoken[0]["start_s"]),
                float(spoken[0]["end_s"]),
                0.6,
                e.reason,
                e.fix,
            )
        )
    title_words = content_words(title or "")
    main_point_at: float | None = None
    for w in spoken:
        text = str(w["text"])
        if (title_words and content_words(text) & title_words) or (
            not title_words and has_hook_line(text) and not starts_with_greeting(text)
        ):
            main_point_at = float(w["start_s"])
            break
    if main_point_at is None:
        main_point_at = float(spoken[min(len(spoken) - 1, 3)]["start_s"])
    if main_point_at > TARGET_INTRO_S + 5:
        e = explain("slow_intro", 0.0, main_point_at)
        severity = min(1.0, (main_point_at - TARGET_INTRO_S) / 45.0)
        out.append(
            WeakSegment("slow_intro", 0.0, main_point_at, round(severity, 3), e.reason, e.fix)
        )
    return out


def detect_weak_segments(
    windows: Sequence[Mapping[str, Any]], *, title: str | None = None
) -> list[WeakSegment]:
    found = _intro(windows, title)
    specs = (
        ("static_visual", "static", "static_visual"),
        ("silence_share", "dead_air", "dead_air"),
        ("off_topic", "tangent", "tangent"),
        ("low_audio_energy", "low_energy", "low_energy"),
        ("repetition", "repetition", "repetition"),
    )
    for flag, kind, template in specs:
        for start, end in _runs(windows, flag):
            if end - start < MIN_SECONDS[kind]:
                continue
            e = explain(template, start, end)
            severity = min(1.0, (end - start) / (3 * MIN_SECONDS[kind]))
            found.append(WeakSegment(kind, start, end, round(severity, 3), e.reason, e.fix))
    found.sort(key=lambda s: (s.start_s, -s.severity))
    return found
