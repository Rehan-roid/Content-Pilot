"""Module 01 (M2 part) — Virality *potential* score with its breakdown.

Implements the "Virality score" output of the Video Analysis feature: a
score out of 100, always shown with its five-part breakdown —

* **Hook** (first 5-15 seconds)
* **Pacing and structure**
* **Packaging fit** (title and thumbnail match the content)
* **Topic demand** (from Creator Radar niche data)
* **Audio and visual quality**

It is presented as *potential*, not a prediction: CTR and retention cannot be
seen before publishing, so the score measures how well the video follows
patterns that tend to perform. Each component is derived from M2 models and
the retention analysis so the breakdown and the drop-off map never disagree.
Feature extraction itself stays with M1.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from intelligence.module_05_retention_intelligence.pipeline import RetentionReport
from intelligence.module_05_retention_intelligence.retention_explanations import fmt_ts
from ml_engine.features.training_feature_builder import content_words, quality_features
from ml_engine.inference.predict import Predictor, get_predictor

RUBRIC_ID = "virality_potential"
RUBRIC_VERSION = "0.1.0"

WEIGHTS: Mapping[str, float] = {
    "hook": 0.25,
    "pacing": 0.25,
    "packaging": 0.15,
    "demand": 0.15,
    "quality": 0.20,
}
LABELS: Mapping[str, str] = {
    "hook": "Hook",
    "pacing": "Pacing",
    "packaging": "Title & thumbnail fit",
    "demand": "Topic demand",
    "quality": "Audio & visuals",
}


def _clip01(v: float) -> float:
    return min(1.0, max(0.0, v))


def _score(v: float) -> int:
    return max(0, min(100, int(round(v))))


@dataclass
class ComponentScore:
    key: str
    score: int
    note: str
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return LABELS[self.key]


@dataclass
class ViralityScore:
    overall: int
    components: list[ComponentScore]
    strengths: list[dict[str, Any]]
    label: str = "potential"
    rubric: str = f"{RUBRIC_ID}@{RUBRIC_VERSION}"

    def component(self, key: str) -> ComponentScore:
        return next(c for c in self.components if c.key == key)

    def breakdown(self) -> list[dict[str, Any]]:
        """Backend/frontend shape: ``[{key, label, score, note}]``."""
        return [
            {"key": c.key, "label": c.label, "score": c.score, "note": c.note}
            for c in self.components
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall,
            "label": self.label,
            "rubric": self.rubric,
            "breakdown": self.breakdown(),
            "evidence": {c.key: c.evidence for c in self.components},
            "strengths": self.strengths,
        }


# -- components -------------------------------------------------------------------
def _hook(report: RetentionReport) -> ComponentScore:
    r15 = report.curve.retention_at(min(15.0, report.duration_s))
    score = 30 + 60 * _clip01((r15 - 0.74) / 0.16)
    kinds = {w.kind for w in report.weak_segments}
    first = report.curve.windows[0] if report.curve.windows else None
    hook_line = bool(first and first.contributions.get("has_hook_line", 0) < -0.1)
    if "greeting_intro" in kinds:
        score -= 12
    slow = next((w for w in report.weak_segments if w.kind == "slow_intro"), None)
    if slow:
        score -= 20 * slow.severity
    if score >= 75:
        note = "Strong opening: most viewers should still be watching at 0:15."
    elif slow:
        note = f"The main point arrives at {fmt_ts(slow.end_s)}; get there within 15 seconds."
    elif "greeting_intro" in kinds:
        note = "Opens with a greeting; lead with the hook instead."
    else:
        note = "The opening is slow; tighten the first 10 seconds."
    return ComponentScore(
        "hook",
        _score(score),
        note,
        {
            "predicted_retention_at_15s": round(r15, 3),
            "hook_line_detected": hook_line,
        },
    )


def _pacing(report: RetentionReport) -> ComponentScore:
    body = [
        w for w in report.curve.windows if w.start_s >= 15.0 and w.end_s <= report.duration_s * 0.92
    ] or report.curve.windows
    h10 = [1 - (1 - w.hazard) ** (10.0 / max(1e-9, w.end_s - w.start_s)) for w in body]
    mean_h = sum(h10) / len(h10) if h10 else 0.04
    score = 95 - 70 * _clip01((mean_h - 0.03) / 0.05)
    reps = sum(1 for w in report.weak_segments if w.kind == "repetition")
    score -= min(15, 5 * reps)
    slow = [
        w for w in report.weak_segments if w.kind in ("static", "low_energy", "dead_air", "tangent")
    ]
    if not slow and not reps:
        note = "Visual changes and delivery keep momentum moving."
    else:
        worst = max(slow, key=lambda w: w.severity) if slow else None
        note = (
            f"{len(slow)} slow stretch(es); the biggest is "
            f"{fmt_ts(worst.start_s)}-{fmt_ts(worst.end_s)}."
            if worst
            else f"{reps} repeated point(s) slow the middle down."
        )
    return ComponentScore(
        "pacing",
        _score(score),
        note,
        {
            "mean_exit_chance_per_10s": round(mean_h, 4),
            "slow_stretches": len(slow),
            "repetitions": reps,
        },
    )


def _packaging(
    report: RetentionReport, title: str | None, packaging_score: float | None
) -> ComponentScore:
    if not title:
        return ComponentScore(
            "packaging", 55, "Add a planned title next time to verify promise-to-payoff fit."
        )
    words = content_words(title)
    payoff = report.payoff
    # How early the title's terms show up in the content (only knowable with a transcript).
    overlap: float | None = None
    if payoff.status != "unknown" and words:
        stated = payoff.promise_stated_at_s
        overlap = 0.0 if stated is None else 1.0 if stated <= 30 else 0.5
    parts: list[float] = []
    if overlap is not None:
        parts.append(overlap * (0.6 if payoff.status in ("late", "missing") else 1.0))
    if packaging_score is not None:
        parts.append(_clip01(packaging_score / 100.0))
    fit = sum(parts) / len(parts) if parts else 0.65
    score = 35 + 60 * fit
    if payoff.status == "missing":
        note = "The video never clearly delivers the title's promise."
    elif payoff.status == "late":
        note = f"The title's payoff arrives late ({fmt_ts(payoff.payoff_at_s or 0)})."
    elif overlap == 1.0:
        note = "The title's promise is stated early and paid off."
    else:
        note = (
            "Title sets a clear promise."
            if fit >= 0.7
            else "Reinforce the title's core promise in the opening."
        )
    return ComponentScore(
        "packaging",
        _score(score),
        note,
        {
            "promise_stated_at_s": payoff.promise_stated_at_s,
            "payoff_status": payoff.status,
            "packaging_score": packaging_score,
        },
    )


def _demand(topic_demand: float | None, niche: str | None) -> ComponentScore:
    if topic_demand is None:
        return ComponentScore(
            "demand",
            60,
            "No live niche data for this topic yet; demand is shown as neutral.",
            {"measured": False},
        )
    d = _clip01(topic_demand)
    note = (
        f"Strong current viewer interest{f' in {niche}' if niche else ''}."
        if d >= 0.68
        else "Moderate demand right now."
        if d >= 0.4
        else "Demand is soft right now."
    )
    return ComponentScore(
        "demand", _score(25 + 70 * d), note, {"measured": True, "demand": round(d, 3)}
    )


def _quality_video(summary: Any, predictor: Predictor) -> ComponentScore:
    pred = predictor.predict("quality_model", quality_features(summary))
    note = "; ".join(pred.reasons[:2]) + "." if pred.reasons else "Production quality looks fine."
    return ComponentScore(
        "quality",
        _score(pred.value * 100),
        note,
        {
            "model": f"{pred.model_id}@{pred.version}",
            "confidence": pred.confidence,
        },
    )


def _quality_script(report: RetentionReport, sentence_count: int) -> ComponentScore:
    score = 55.0
    score += 15 if report.payoff.status == "on_time" else 0
    score += 15 if report.payoff.ending_has_takeaway else 0
    score += 10 if not any(w.kind == "repetition" for w in report.weak_segments) else 0
    score += 5 if sentence_count >= 8 else 0
    note = (
        "Clear structure with a payoff and a closing takeaway."
        if score >= 80
        else "Add a clear closing takeaway or next-watch bridge at the end."
    )
    return ComponentScore("quality", _score(score), note, {"basis": "script structure"})


def _strengths(report: RetentionReport, comps: list[ComponentScore]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    by_key = {c.key: c for c in comps}
    if by_key["hook"].score >= 75:
        out.append({"at_s": 0, "text": "Opening grabs attention without dead air."})
    if report.payoff.status == "on_time" and report.payoff.payoff_at_s is not None:
        at = report.payoff.payoff_at_s
        out.append({"at_s": int(at), "text": f"Delivers the title's promise at {fmt_ts(at)}."})
    for r in report.replays[:2]:
        out.append({"at_s": int(r.start_s), "text": r.reason})
    steady = [s for s in report.segments if s.risk == "low" and s.end_s - s.start_s >= 30]
    if steady:
        s = max(steady, key=lambda s: s.end_s - s.start_s)
        out.append(
            {
                "at_s": int(s.start_s),
                "text": f"Steady stretch {fmt_ts(s.start_s)}-{fmt_ts(s.end_s)} holds viewers well.",
            }
        )
    if report.payoff.ending_has_takeaway:
        out.append({"at_s": int(report.duration_s * 0.9), "text": "Ends with a clear takeaway."})
    return out[:4]


def _combine(comps: list[ComponentScore], report: RetentionReport) -> ViralityScore:
    overall = _score(sum(WEIGHTS[c.key] * c.score for c in comps))
    return ViralityScore(overall, comps, _strengths(report, comps))


# -- public API --------------------------------------------------------------------
def score_video(
    summary: Any,
    retention: RetentionReport,
    *,
    title: str | None = None,
    niche: str | None = None,
    topic_demand: float | None = None,
    packaging_score: float | None = None,
    predictor: Predictor | None = None,
) -> ViralityScore:
    """Virality potential for an uploaded video (backend summary or M1 bundle summary)."""
    predictor = predictor or get_predictor()
    comps = [
        _hook(retention),
        _pacing(retention),
        _packaging(retention, title, packaging_score),
        _demand(topic_demand, niche),
        _quality_video(summary, predictor),
    ]
    return _combine(comps, retention)


def score_script(
    script: str,
    retention: RetentionReport,
    *,
    title: str | None = None,
    niche: str | None = None,
    topic_demand: float | None = None,
    packaging_score: float | None = None,
) -> ViralityScore:
    """Virality potential for a script-only "early check" before filming."""
    from ml_engine.features.training_feature_builder import split_sentences

    comps = [
        _hook(retention),
        _pacing(retention),
        _packaging(retention, title, packaging_score),
        _demand(topic_demand, niche),
        _quality_script(retention, len(split_sentences(script))),
    ]
    return _combine(comps, retention)


def as_dict(score: ViralityScore) -> dict[str, Any]:
    data = score.to_dict()
    data["components"] = [asdict(c) | {"label": c.label} for c in score.components]
    return data
