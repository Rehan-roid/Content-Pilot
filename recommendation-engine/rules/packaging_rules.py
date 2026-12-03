"""Packaging rules: title checks, better title variants and thumbnail checks."""

from __future__ import annotations

from collections.abc import Sequence

from intelligence.module_04_packaging_intelligence.thumbnail_scoring import ThumbnailScore
from intelligence.module_04_packaging_intelligence.variant_heuristic_scoring import TitleScore

from rules import Recommendation

#: Importance of each title / thumbnail check when it fails.
TITLE_IMPACT = {
    "length": 0.55,
    "front_load": 0.45,
    "curiosity": 0.5,
    "specificity": 0.3,
    "emotion": 0.2,
    "clarity": 0.4,
    "clickbait": 0.5,
    "relevance": 0.6,
}
THUMB_IMPACT = {
    "readability": 0.7,
    "focus": 0.55,
    "text": 0.5,
    "face": 0.3,
    "contrast": 0.5,
    "timestamp": 0.45,
}
BETTER_VARIANT_MARGIN = 8


def evaluate(
    title: TitleScore | None = None,
    thumbnail: ThumbnailScore | None = None,
    alternatives: Sequence[TitleScore] = (),
) -> list[Recommendation]:
    recs: list[Recommendation] = []
    if title:
        for c in title.checks:
            if c.status == "pass":
                continue
            severity = 1.0 if c.status == "fail" else 0.5
            recs.append(
                Recommendation(
                    rule=f"packaging.title.{c.key}",
                    category="packaging",
                    action=c.detail,
                    reason=f"Title check '{c.label}' is {c.status}.",
                    impact=TITLE_IMPACT.get(c.key, 0.3) * severity,
                    # Text heuristics, not CTR data: keep them below content fixes.
                    confidence=0.45,
                    effort=0.1,
                    evidence={"title": title.title, "points": c.points},
                )
            )
        better = [
            a
            for a in alternatives
            if a.score >= title.score + BETTER_VARIANT_MARGIN and a.title != title.title
        ]
        if better:
            best = max(better, key=lambda a: a.score)
            recs.append(
                Recommendation(
                    rule="packaging.title.better_variant",
                    category="packaging",
                    action=f'Consider the title "{best.title}" ({best.angle} angle).',
                    reason=f"It scores {best.score} against {title.score} for the current title.",
                    impact=0.6,
                    confidence=0.5,
                    effort=0.05,
                    evidence={"current": title.score, "alternative": best.score},
                )
            )
    if thumbnail:
        for c in thumbnail.checks:
            if c.status == "pass":
                continue
            severity = 1.0 if c.status == "fail" else 0.5
            recs.append(
                Recommendation(
                    rule=f"packaging.thumbnail.{c.key}",
                    category="packaging",
                    action=c.detail,
                    reason=f"Thumbnail check '{c.label}' is {c.status}.",
                    impact=THUMB_IMPACT.get(c.key, 0.3) * severity,
                    confidence=0.6,
                    effort=0.3,
                    evidence={"points": c.points},
                )
            )
    return recs
