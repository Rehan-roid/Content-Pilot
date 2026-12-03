"""Speech and audio pacing feature extraction implementation (Phase 2B).

Computes speech duration, pause distribution, leading/trailing silence, and
speech rate (words per minute) from timestamped Whisper transcript segments
and/or Silero VAD speech intervals without fabricating unavailable text metrics.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from foundation import (
    BaseFeatureExtractor,
    FeatureRecord,
    MediaInputError,
    get_logger,
)

logger = get_logger(__name__)


class PacingAnalyzer(BaseFeatureExtractor):
    """Computes speech rate, pause cadence, and opening-hook timing signals."""

    module_name = "audio.pacing"

    def analyze(
        self,
        speech_segments: Sequence[Mapping[str, Any] | FeatureRecord],
        *,
        duration_seconds: float,
        vad_segments: Sequence[Mapping[str, Any] | FeatureRecord] | None = None,
        min_pause_seconds: float = 0.15,
    ) -> list[FeatureRecord]:
        """Derive pacing metrics from timestamped Whisper and/or VAD segments."""
        if not math.isfinite(duration_seconds) or duration_seconds <= 0.0:
            raise MediaInputError(
                "duration_seconds must be a positive finite number.",
                context={"duration_seconds": duration_seconds},
            )
        if not math.isfinite(min_pause_seconds) or min_pause_seconds < 0.0:
            raise MediaInputError(
                "min_pause_seconds must be a non-negative finite number.",
                context={"min_pause_seconds": min_pause_seconds},
            )

        normalized_speech = [
            _normalize_segment(seg, duration_seconds=duration_seconds, idx=idx)
            for idx, seg in enumerate(speech_segments)
        ]

        if vad_segments is not None:
            timing_source = [
                _normalize_segment(seg, duration_seconds=duration_seconds, idx=idx)
                for idx, seg in enumerate(vad_segments)
            ]
        else:
            timing_source = normalized_speech

        merged_intervals = _merge_intervals(timing_source)
        speech_duration = sum(end - start for start, end in merged_intervals)
        speech_duration = min(duration_seconds, max(0.0, speech_duration))
        pause_duration = max(0.0, duration_seconds - speech_duration)
        speech_ratio = speech_duration / duration_seconds

        if merged_intervals:
            leading_silence = merged_intervals[0][0]
            trailing_silence = max(0.0, duration_seconds - merged_intervals[-1][1])
        else:
            leading_silence = duration_seconds
            trailing_silence = duration_seconds

        pauses: list[float] = []
        for idx in range(1, len(merged_intervals)):
            gap = merged_intervals[idx][0] - merged_intervals[idx - 1][1]
            if gap >= min_pause_seconds and gap > 0.0:
                pauses.append(gap)

        pause_count = len(pauses)
        total_inter_pause = sum(pauses)
        mean_pause = total_inter_pause / pause_count if pause_count > 0 else 0.0
        min_pause = min(pauses) if pause_count > 0 else 0.0
        max_pause = max(pauses) if pause_count > 0 else 0.0
        std_pause = (
            math.sqrt(sum((p - mean_pause) ** 2 for p in pauses) / pause_count)
            if pause_count > 0
            else 0.0
        )

        word_count = sum(len(seg["text"].split()) for seg in normalized_speech if seg["text"])
        has_transcript_text = any(bool(seg["text"]) for seg in normalized_speech)

        provenance = self.build_provenance(
            "timestamp_pacing_vad_whisper" if vad_segments is not None else "timestamp_pacing"
        )

        records: list[FeatureRecord] = [
            FeatureRecord(
                name="speech_duration_seconds",
                value=round(speech_duration, 6),
                unit="seconds",
                provenance=provenance,
            ),
            FeatureRecord(
                name="pause_duration_seconds",
                value=round(pause_duration, 6),
                unit="seconds",
                provenance=provenance,
            ),
            FeatureRecord(
                name="speech_ratio",
                value=round(speech_ratio, 6),
                unit="ratio",
                provenance=provenance,
            ),
            FeatureRecord(
                name="leading_silence_seconds",
                value=round(leading_silence, 6),
                unit="seconds",
                provenance=provenance,
            ),
            FeatureRecord(
                name="trailing_silence_seconds",
                value=round(trailing_silence, 6),
                unit="seconds",
                provenance=provenance,
            ),
            FeatureRecord(
                name="pause_distribution",
                value={
                    "pause_count": pause_count,
                    "min_pause_threshold_seconds": min_pause_seconds,
                    "total_inter_speech_pause_seconds": round(total_inter_pause, 6),
                    "mean_pause_seconds": round(mean_pause, 6),
                    "std_pause_seconds": round(std_pause, 6),
                    "min_pause_seconds": round(min_pause, 6),
                    "max_pause_seconds": round(max_pause, 6),
                },
                unit="seconds",
                provenance=provenance,
            ),
        ]

        if has_transcript_text:
            wpm_total = (word_count / duration_seconds) * 60.0
            wpm_speaking = (word_count / speech_duration) * 60.0 if speech_duration > 0.0 else 0.0
            records.append(
                FeatureRecord(
                    name="speech_rate",
                    value={
                        "word_count": word_count,
                        "words_per_minute_total": round(wpm_total, 6),
                        "words_per_minute_speaking": round(wpm_speaking, 6),
                    },
                    unit="words_per_minute",
                    provenance=provenance,
                )
            )

        records.append(
            FeatureRecord(
                name="pacing_summary",
                value={
                    "duration_seconds": round(duration_seconds, 6),
                    "input_segment_count": len(normalized_speech),
                    "merged_speech_interval_count": len(merged_intervals),
                    "has_transcript_text": has_transcript_text,
                    "used_vad_intervals": vad_segments is not None,
                },
                unit=None,
                provenance=provenance,
            )
        )

        self.logger.debug(
            "Computed pacing metrics (duration=%.2fs, speech_ratio=%.3f, pauses=%d, words=%d)",
            duration_seconds,
            speech_ratio,
            pause_count,
            word_count,
        )
        return records


def _normalize_segment(
    segment: Mapping[str, Any] | FeatureRecord,
    *,
    duration_seconds: float,
    idx: int,
) -> dict[str, Any]:
    raw: Mapping[str, Any]
    if isinstance(segment, FeatureRecord):
        if not isinstance(segment.value, Mapping):
            raise MediaInputError(
                "FeatureRecord passed to PacingAnalyzer must carry a dictionary value.",
                context={"segment_index": idx, "record_name": segment.name},
            )
        raw = segment.value
    else:
        raw = segment

    raw_start = raw.get("start_seconds", raw.get("start"))
    raw_end = raw.get("end_seconds", raw.get("end"))
    if raw_start is None or raw_end is None:
        raise MediaInputError(
            "Speech segment is missing start/end timestamps.",
            context={"segment_index": idx},
        )

    try:
        start = float(raw_start)
        end = float(raw_end)
    except (TypeError, ValueError) as exc:
        raise MediaInputError(
            "Speech segment timestamps must be numeric.",
            context={"segment_index": idx},
        ) from exc

    if not math.isfinite(start) or not math.isfinite(end):
        raise MediaInputError(
            "Speech segment timestamps must be finite.",
            context={"segment_index": idx},
        )
    if start < 0.0 or end < start:
        raise MediaInputError(
            "Speech segment has negative start or end < start.",
            context={"segment_index": idx, "start": start, "end": end},
        )
    if start > duration_seconds + 1e-3:
        raise MediaInputError(
            "Speech segment start exceeds total audio duration.",
            context={"segment_index": idx, "start": start, "duration_seconds": duration_seconds},
        )

    clamped_start = min(duration_seconds, start)
    clamped_end = min(duration_seconds, max(clamped_start, end))
    text = str(raw.get("text", "")).strip()
    return {"start": clamped_start, "end": clamped_end, "text": text}


def _merge_intervals(segments: Sequence[Mapping[str, Any]]) -> list[tuple[float, float]]:
    intervals = sorted(
        ((float(seg["start"]), float(seg["end"])) for seg in segments if seg["end"] > seg["start"]),
        key=lambda item: item[0],
    )
    if not intervals:
        return []

    merged: list[tuple[float, float]] = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged
