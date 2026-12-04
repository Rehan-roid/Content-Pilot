"""Structural validation for raw dataset rows, before any model sees them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ml_engine.datasets.prepare import parse_timestamp


@dataclass
class ValidationReport:
    """What validation found; ``bad_rows`` indexes into the raw sequence."""

    n_rows: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    bad_rows: list[int] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> dict[str, Any]:
        return {
            "rows": self.n_rows,
            "ok": self.ok,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "bad_rows": self.bad_rows[:20],
        }


def validate_records(raw: Sequence[Mapping[str, Any]]) -> ValidationReport:
    """Check required identity/time fields and numeric payloads.

    A row is flagged (never silently repaired) when it cannot be used: missing
    ids, an unusable timestamp, non-numeric features/outcomes or a duplicate
    ``(creator_id, video_id)`` pair.
    """
    report = ValidationReport(n_rows=len(raw))
    seen: dict[tuple[str, str], int] = {}

    for index, row in enumerate(raw):
        if not isinstance(row, Mapping):
            report.errors.append(f"row {index}: not an object")
            report.bad_rows.append(index)
            continue

        creator_id = str(row.get("creator_id", "")).strip()
        video_id = str(row.get("video_id", "")).strip()
        if not creator_id:
            report.errors.append(f"row {index}: missing creator_id")
            report.bad_rows.append(index)
        if not video_id:
            report.errors.append(f"row {index}: missing video_id")
            report.bad_rows.append(index)

        try:
            parse_timestamp(row.get("published_at", ""))
        except ValueError as exc:
            report.errors.append(f"row {index}: {exc}")
            report.bad_rows.append(index)

        for section in ("features", "outcomes"):
            payload = row.get(section)
            if payload is None:
                continue
            if not isinstance(payload, Mapping):
                report.errors.append(f"row {index}: {section} is not an object")
                report.bad_rows.append(index)
                continue
            for name, value in payload.items():
                if value is None:
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    report.warnings.append(f"row {index}: {section}.{name} is not numeric")

        key = (creator_id, video_id)
        if creator_id and video_id:
            if key in seen:
                report.errors.append(
                    f"row {index}: duplicate video {video_id!r} for creator {creator_id!r} "
                    f"(first seen at row {seen[key]})"
                )
                report.bad_rows.append(index)
            else:
                seen[key] = index

    report.bad_rows = sorted(set(report.bad_rows))
    return report
