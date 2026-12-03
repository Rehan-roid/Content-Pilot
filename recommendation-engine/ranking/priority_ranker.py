"""Order recommendations by value (impact x confidence per unit of effort).

Also removes duplicates — the same advice for the same moment from two rules
— and produces the "top 3 fixes" summary the research doc suggests showing
above the detailed review.
"""

from __future__ import annotations

from collections.abc import Iterable

from ml_engine.features.training_feature_builder import content_words, jaccard
from rules import Recommendation

SAME_MOMENT_S = 5.0
SAME_TEXT = 0.6


def _duplicate(a: Recommendation, b: Recommendation) -> bool:
    if a.rule == b.rule and a.at_s == b.at_s:
        return True
    near = (
        a.at_s is not None and b.at_s is not None and abs(a.at_s - b.at_s) <= SAME_MOMENT_S
    ) or (a.at_s is None and b.at_s is None)
    return near and jaccard(content_words(a.action), content_words(b.action)) >= SAME_TEXT


def rank(recommendations: Iterable[Recommendation], k: int | None = None) -> list[Recommendation]:
    ordered = sorted(
        recommendations,
        key=lambda r: (-r.value, r.at_s if r.at_s is not None else float("inf"), r.rule),
    )
    kept: list[Recommendation] = []
    for rec in ordered:
        if any(_duplicate(rec, k_) for k_ in kept):
            continue
        kept.append(rec)
        if k is not None and len(kept) >= k:
            break
    for i, rec in enumerate(kept, start=1):
        rec.priority = 1 if i <= 2 else 2 if i <= 4 else 3
    return kept


def top_fixes(recommendations: Iterable[Recommendation], k: int = 3) -> list[Recommendation]:
    """The few changes to make first."""
    return rank(recommendations, k=k)
