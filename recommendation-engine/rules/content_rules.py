"""Content rules: hook, intro, production quality and topic demand."""

from __future__ import annotations

from intelligence.module_01_content_intelligence.quality_scoring import ViralityScore
from intelligence.module_05_retention_intelligence.pipeline import RetentionReport
from intelligence.module_05_retention_intelligence.retention_explanations import fmt_ts

from rules import Recommendation, clamp01

HOOK_THRESHOLD = 65
QUALITY_THRESHOLD = 65
DEMAND_THRESHOLD = 45


def evaluate(
    virality: ViralityScore, retention: RetentionReport | None = None
) -> list[Recommendation]:
    recs: list[Recommendation] = []
    hook = virality.component("hook")
    weak = {w.kind: w for w in (retention.weak_segments if retention else [])}

    slow = weak.get("slow_intro")
    if slow:
        recs.append(
            Recommendation(
                rule="content.slow_intro",
                category="content",
                action=(
                    f"Intro runs {int(slow.end_s)} seconds before the main point; "
                    "cut it to about 15."
                ),
                reason=slow.reason,
                impact=clamp01(0.55 + 0.4 * slow.severity),
                confidence=0.75,
                effort=0.3,
                at_s=0.0,
                evidence={"main_point_at_s": slow.end_s},
            )
        )
    if "greeting_intro" in weak:
        recs.append(
            Recommendation(
                rule="content.greeting_intro",
                category="content",
                action="Replace the opening greeting with your hook line.",
                reason="Viewers decide in the first seconds; a greeting spends them.",
                impact=0.55,
                confidence=0.8,
                effort=0.2,
                at_s=0.0,
            )
        )
    if hook.score < HOOK_THRESHOLD and not slow and "greeting_intro" not in weak:
        recs.append(
            Recommendation(
                rule="content.weak_hook",
                category="content",
                action="Open directly on the core tension or the visual reveal within 5 seconds.",
                reason=hook.note,
                impact=clamp01(0.5 + (HOOK_THRESHOLD - hook.score) / 100),
                confidence=0.6,
                effort=0.4,
                at_s=0.0,
                evidence=dict(hook.evidence),
            )
        )

    quality = virality.component("quality")
    if quality.score < QUALITY_THRESHOLD:
        recs.append(
            Recommendation(
                rule="content.production_quality",
                category="content",
                action=f"Improve production quality: {quality.note.rstrip('.')}.",
                reason=f"Audio & visuals scored {quality.score}/100.",
                impact=clamp01(0.3 + (QUALITY_THRESHOLD - quality.score) / 100),
                confidence=0.55,
                effort=0.6,
                evidence=dict(quality.evidence),
            )
        )

    demand = virality.component("demand")
    if demand.evidence.get("measured") and demand.score < DEMAND_THRESHOLD:
        recs.append(
            Recommendation(
                rule="content.low_demand",
                category="topic",
                action=(
                    "Demand for this topic is soft; frame it around a rising sub-topic "
                    "or a timely angle."
                ),
                reason=demand.note,
                impact=0.4,
                confidence=0.45,
                effort=0.5,
            )
        )

    if retention and retention.payoff.status == "late" and retention.payoff.payoff_at_s is not None:
        at = retention.payoff.payoff_at_s
        recs.append(
            Recommendation(
                rule="content.tease_payoff",
                category="content",
                action=(
                    "Tease the answer in the first 15 seconds; "
                    f"the payoff only lands at {fmt_ts(at)}."
                ),
                reason="A promise that pays off late loses viewers before they get there.",
                impact=0.5,
                confidence=0.6,
                effort=0.25,
                at_s=0.0,
                evidence={"payoff_at_s": at},
            )
        )
    return recs
