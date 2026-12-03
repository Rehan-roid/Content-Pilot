"""Cross-modal timestamp alignment implementation.

Synchronizes point-timestamped visual features (frames, visual stats, CLIP
embeddings, face detections, OCR text), scene transitions, and interval-based
audio/NLP features (Whisper transcript segments, Silero VAD intervals, text
sentiment, text embeddings) onto configurable fixed time windows without
losing original timestamps.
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


class TimestampAligner(BaseFeatureExtractor):
    """Aligns extracted multimodal signals onto a shared timeline."""

    module_name = "fusion.timestamp_alignment"

    def align(
        self,
        events: Sequence[Mapping[str, Any] | FeatureRecord],
        *,
        window_seconds: float = 1.0,
    ) -> list[FeatureRecord]:
        """Synchronize cross-modal point and interval events into fixed time windows."""
        if not math.isfinite(window_seconds) or window_seconds <= 0.0:
            raise MediaInputError(
                "window_seconds must be a positive finite number.",
                context={"window_seconds": window_seconds},
            )

        if not events:
            return []

        windows: dict[int, list[dict[str, Any]]] = {}
        for idx, event in enumerate(events):
            normalized = _normalize_temporal_event(event, idx=idx)
            if normalized is None:
                continue

            if normalized["event_kind"] == "point":
                ts = float(normalized["timestamp_seconds"])
                win_idx = math.floor(ts / window_seconds)
                windows.setdefault(win_idx, []).append(normalized)
            else:
                start_s = float(normalized["start_seconds"])
                end_s = float(normalized["end_seconds"])
                first_win = math.floor(start_s / window_seconds)
                if end_s <= start_s:
                    windows.setdefault(first_win, []).append({**normalized, "overlap_seconds": 0.0})
                else:
                    last_win = math.floor((end_s - 1e-12) / window_seconds)
                    for win_idx in range(first_win, max(first_win, last_win) + 1):
                        win_start = win_idx * window_seconds
                        win_end = (win_idx + 1) * window_seconds
                        overlap = max(0.0, min(end_s, win_end) - max(start_s, win_start))
                        windows.setdefault(win_idx, []).append(
                            {**normalized, "overlap_seconds": round(overlap, 6)}
                        )

        if not windows:
            return []

        provenance = self.build_provenance("fixed_window_timestamp_alignment")
        records: list[FeatureRecord] = []

        for win_idx in sorted(windows.keys()):
            win_events = windows[win_idx]
            modalities = sorted(
                {
                    str(ev["module"]).split(".", 1)[0]
                    if "." in str(ev["module"])
                    else str(ev["module"])
                    for ev in win_events
                }
            )
            win_start = round(win_idx * window_seconds, 6)
            win_end = round((win_idx + 1) * window_seconds, 6)
            records.append(
                FeatureRecord(
                    name="aligned_time_window",
                    value={
                        "window_index": win_idx,
                        "window_start_seconds": win_start,
                        "window_end_seconds": win_end,
                        "window_seconds": window_seconds,
                        "event_count": len(win_events),
                        "modalities": modalities,
                        "events": win_events,
                    },
                    unit="seconds",
                    provenance=provenance,
                )
            )

        self.logger.debug(
            "Aligned %d input items into %d time windows (window=%.2fs)",
            len(events),
            len(records),
            window_seconds,
        )
        return records


def _normalize_temporal_event(
    event: Mapping[str, Any] | FeatureRecord,
    *,
    idx: int,
) -> dict[str, Any] | None:
    payload: Mapping[str, Any]

    if isinstance(event, FeatureRecord):
        module_name = event.provenance.module
        event_name = event.name
        if not isinstance(event.value, Mapping):
            return None
        payload = event.value
        confidence = event.confidence
    else:
        module_name = str(event.get("module") or "external")
        event_name = str(event.get("name") or event.get("type") or "event")
        raw_payload = event.get("payload")
        payload = raw_payload if isinstance(raw_payload, Mapping) else event
        raw_conf = event.get("confidence")
        confidence = float(raw_conf) if raw_conf is not None else None

    raw_start = payload.get("start_seconds", payload.get("start"))
    raw_end = payload.get("end_seconds", payload.get("end"))
    raw_ts = payload.get("timestamp_seconds")

    compact_details = {k: v for k, v in payload.items() if k != "embedding"}

    if raw_start is not None and raw_end is not None:
        start_s = _parse_finite_non_negative(raw_start, field="start_seconds", idx=idx)
        end_s = _parse_finite_non_negative(raw_end, field="end_seconds", idx=idx)
        if end_s < start_s:
            raise MediaInputError(
                "Temporal event has end_seconds < start_seconds.",
                context={"event_index": idx, "start_seconds": start_s, "end_seconds": end_s},
            )
        out: dict[str, Any] = {
            "event_name": event_name,
            "module": module_name,
            "event_kind": "interval",
            "start_seconds": start_s,
            "end_seconds": end_s,
            "details": compact_details,
        }
        if raw_ts is not None:
            out["timestamp_seconds"] = _parse_finite_non_negative(
                raw_ts,
                field="timestamp_seconds",
                idx=idx,
            )
        if confidence is not None:
            out["confidence"] = confidence
        return out

    if raw_ts is not None:
        ts = _parse_finite_non_negative(raw_ts, field="timestamp_seconds", idx=idx)
        out = {
            "event_name": event_name,
            "module": module_name,
            "event_kind": "point",
            "timestamp_seconds": ts,
            "details": compact_details,
        }
        if (
            "previous_timestamp_seconds" in payload
            and payload["previous_timestamp_seconds"] is not None
        ):
            out["previous_timestamp_seconds"] = _parse_finite_non_negative(
                payload["previous_timestamp_seconds"],
                field="previous_timestamp_seconds",
                idx=idx,
            )
        if confidence is not None:
            out["confidence"] = confidence
        return out

    return None


def _parse_finite_non_negative(value: Any, *, field: str, idx: int) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise MediaInputError(
            f"Temporal event '{field}' must be numeric.",
            context={"event_index": idx, "field": field},
        ) from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise MediaInputError(
            f"Temporal event '{field}' must be finite and non-negative.",
            context={"event_index": idx, "field": field, "value": value},
        )
    return round(parsed, 6)
