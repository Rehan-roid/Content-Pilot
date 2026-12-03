"""Retention rules: one timestamped fix per weak stretch or real drop.

Impact is scaled by how many viewers are still watching at that moment —
fixing a leak at 0:40 matters more than the same leak at 9:40.
"""

from __future__ import annotations

from intelligence.module_05_retention_intelligence.pipeline import RetentionReport

from rules import Recommendation, clamp01

#: Typical effort to fix each kind of weak segment.
EFFORT = {
    "slow_intro": 0.3,
    "greeting_intro": 0.2,
    "static": 0.45,
    "dead_air": 0.15,
    "tangent": 0.25,
    "low_energy": 0.7,
    "repetition": 0.2,
    "payoff_late": 0.35,
    "payoff_missing": 0.6,
    "no_takeaway": 0.2,
}
#: Kinds already covered by content rules (avoid duplicate advice).
HANDLED_ELSEWHERE = {"slow_intro", "greeting_intro"}


def evaluate(report: RetentionReport) -> list[Recommendation]:
    recs: list[Recommendation] = []
    covered: list[tuple[float, float]] = []

    for p in report.risk_points():
        if p["kind"] in HANDLED_ELSEWHERE or not p.get("fix"):
            continue
        audience = report.curve.retention_at(p["start_s"])
        recs.append(
            Recommendation(
                rule=f"retention.{p['kind']}",
                category="retention",
                action=f"{p['fix']} ({p['reason'][0].lower()}{p['reason'][1:]}).",
                reason=p["reason"],
                impact=clamp01(0.3 + 0.6 * p["severity"] * audience),
                confidence=0.65 if report.label == "predicted" else 0.85,
                effort=EFFORT.get(p["kind"], 0.4),
                at_s=float(p["start_s"]),
                evidence={
                    "severity": p["severity"],
                    "audience_share": round(audience, 3),
                    "label": report.label,
                },
            )
        )
        covered.append((p["start_s"], p["end_s"]))

    intro_handled = any(w.kind in HANDLED_ELSEWHERE for w in report.weak_segments)
    for seg in report.segments:
        if seg.risk != "high" or not seg.fix:
            continue
        if seg.kind == "is_intro" and intro_handled:
            continue  # content rules already give a specific intro fix
        if any(a <= seg.start_s <= b or seg.start_s <= a <= seg.end_s for a, b in covered):
            continue
        recs.append(
            Recommendation(
                rule=f"retention.risk.{seg.kind}",
                category="retention",
                action=seg.fix,
                reason=f"{seg.reason} - predicted high drop-off risk.",
                impact=clamp01(
                    0.25 + 4.0 * (seg.hazard_per_10s - 0.05) * seg.predicted_retention_start
                ),
                confidence=0.55,
                effort=EFFORT.get(seg.kind, 0.4),
                at_s=seg.start_s,
                evidence={"hazard_per_10s": round(seg.hazard_per_10s, 4)},
            )
        )

    for d in report.actual_drops:
        recs.append(
            Recommendation(
                rule="retention.actual_drop",
                category="retention",
                action=d.fix or "Review this moment.",
                reason=d.reason,
                impact=clamp01(0.4 + 4.0 * d.drop),
                confidence=0.9,
                effort=0.4,
                at_s=d.start_s,
                evidence={"drop": round(d.drop, 4), "label": "actual"},
            )
        )
    return recs
