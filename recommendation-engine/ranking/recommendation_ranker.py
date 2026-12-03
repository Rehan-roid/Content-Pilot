"""Final recommendation ranking and the M2 scoring facade for the backend.

Two responsibilities:

1. :class:`RecommendationRanker` — collects rule output for one analysis,
   ranks it by value with category diversity, and returns the ordered list
   plus the "top 3 fixes".
2. :class:`ScoringIntelligence` — implements the backend's
   ``ScoringIntelligencePort`` (``backend/app/services/ports.py`` on the
   ``feat/backend`` branch) on top of the M2 models, intelligence modules and
   rules. ``get_scoring_intelligence()`` is the factory the backend adapter
   (``resolve_scoring_intelligence``) looks for, so wiring it in replaces the
   backend's local stand-in without changing any API code.

Output objects are the backend's port dataclasses when ``app.services.ports``
is importable, and field-for-field identical local dataclasses otherwise.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _ensure_paths() -> None:
    """Make the repo root and recommendation-engine importable (no install step)."""
    here = Path(__file__).resolve()
    for p in (here.parents[2], here.parents[1]):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


_ensure_paths()

from intelligence.module_01_content_intelligence.quality_scoring import (  # noqa: E402
    ViralityScore,
    score_script,
    score_video,
)
from intelligence.module_04_packaging_intelligence.thumbnail_scoring import (  # noqa: E402
    score_thumbnail,
)
from intelligence.module_04_packaging_intelligence.variant_heuristic_scoring import (  # noqa: E402
    TitleScore,
    score_title,
)
from intelligence.module_05_retention_intelligence.payoff_check import PayoffReport  # noqa: E402
from intelligence.module_05_retention_intelligence.pipeline import (  # noqa: E402
    RetentionReport,
    analyse_retention,
    analyse_windows,
)
from intelligence.module_05_retention_intelligence.retention_explanations import (  # noqa: E402
    explain,
    fmt_ts,
)
from intelligence.module_05_retention_intelligence.weak_segment_detection import (  # noqa: E402
    WeakSegment,
)
from intelligence.module_07_creator_radar.demand_competition_scoring import (  # noqa: E402
    TopicSignals,
)
from intelligence.module_07_creator_radar.topic_ranker import (  # noqa: E402
    CreatorProfile,
    RankedTopic,
    rank_topics,
)
from ml_engine.features.training_feature_builder import (  # noqa: E402
    content_words,
    retention_windows,
)
from ml_engine.features.training_feature_builder import (  # noqa: E402
    field as get,
)
from ml_engine.inference.predict import Predictor, get_predictor  # noqa: E402
from ml_engine.models.clip_scoring_model import duration_fit  # noqa: E402
from ranking import priority_ranker  # noqa: E402
from rules import Recommendation, content_rules, packaging_rules, retention_rules  # noqa: E402

ENGINE_ID = "m2_scoring@0.1.0"


# ---------------------------------------------------------------------------
# 1. Ranking
# ---------------------------------------------------------------------------
@dataclass
class RankedRecommendations:
    items: list[Recommendation]
    top_fixes: list[Recommendation]

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": ENGINE_ID,
            "items": [r.to_dict() for r in self.items],
            "top_fixes": [r.to_dict() for r in self.top_fixes],
        }


class RecommendationRanker:
    """Rank by value, then re-order greedily so one category cannot crowd the top."""

    def __init__(self, diversity: float = 0.15) -> None:
        self.diversity = diversity

    def rank(self, recs: Iterable[Recommendation], k: int | None = None) -> RankedRecommendations:
        base = priority_ranker.rank(recs)
        ordered: list[Recommendation] = []
        pool = base[:]
        while pool and (k is None or len(ordered) < k):

            def adjusted(r: Recommendation) -> float:
                same = sum(1 for o in ordered if o.category == r.category)
                return r.value * (1 - self.diversity) ** same

            best = max(pool, key=adjusted)
            ordered.append(best)
            pool.remove(best)
        for i, rec in enumerate(ordered, start=1):
            rec.priority = 1 if i <= 2 else 2 if i <= 4 else 3
        return RankedRecommendations(ordered, ordered[:3])

    def for_video(
        self,
        virality: ViralityScore,
        retention: RetentionReport,
        *,
        title: TitleScore | None = None,
        alternatives: Sequence[TitleScore] = (),
        k: int | None = None,
    ) -> RankedRecommendations:
        recs = [
            *content_rules.evaluate(virality, retention),
            *retention_rules.evaluate(retention),
            *packaging_rules.evaluate(title, None, alternatives),
        ]
        return self.rank(recs, k)


# ---------------------------------------------------------------------------
# 2. Backend port facade
# ---------------------------------------------------------------------------
@dataclass
class _SignalDTO:
    value: float
    label: str


@dataclass
class _SourceDTO:
    label: str
    url: str


@dataclass
class _IdeaAssessment:
    title: str
    why: str
    reasons: list[str]
    demand: Any
    competition: Any
    earning: Any
    score: int
    sources: list[Any]


@dataclass
class _AnalysisAssessment:
    overall_score: int
    duration_s: float
    breakdown: list[dict[str, Any]]
    strengths: list[dict[str, Any]]
    fixes: list[dict[str, Any]]
    dropoff: list[dict[str, Any]]


@dataclass
class _ThumbnailAssessment:
    overall: int
    checks: list[dict[str, Any]]


@dataclass
class _ClipAssessment:
    id: str
    start_s: float
    end_s: float
    title: str
    hook: str
    hashtags: list[str] = field(default_factory=list)
    score: int = 0


def _port_types() -> dict[str, type]:
    try:
        from app.services import ports  # type: ignore[import-not-found]

        return {
            "SignalDTO": ports.SignalDTO,
            "SourceDTO": ports.SourceDTO,
            "IdeaAssessment": ports.IdeaAssessment,
            "AnalysisAssessment": ports.AnalysisAssessment,
            "ThumbnailAssessment": ports.ThumbnailAssessment,
            "ClipAssessment": ports.ClipAssessment,
        }
    except Exception:  # backend not on the path: use identical local shapes
        return {
            "SignalDTO": _SignalDTO,
            "SourceDTO": _SourceDTO,
            "IdeaAssessment": _IdeaAssessment,
            "AnalysisAssessment": _AnalysisAssessment,
            "ThumbnailAssessment": _ThumbnailAssessment,
            "ClipAssessment": _ClipAssessment,
        }


def signal_label(value: float) -> str:
    return "High" if value >= 0.68 else "Medium" if value >= 0.38 else "Low"


def _age_hours(published_at: Any, now: datetime) -> float | None:
    if not published_at:
        return None
    try:
        ts = datetime.fromisoformat(str(published_at).replace("Z", "+00:00"))
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return max(0.0, (now - ts).total_seconds() / 3600)


def _relevant_videos(topic: str, videos: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Search results that are actually about ``topic``.

    No match means competition for this topic was not measured; reusing the
    niche-wide results would report a misleading video count.
    """
    words = content_words(topic)
    return [v for v in videos if content_words(str(v.get("title", ""))) & words]


class ScoringIntelligence:
    """M2 implementation of the backend ``ScoringIntelligencePort``."""

    def __init__(self, predictor: Predictor | None = None, *, now: datetime | None = None) -> None:
        self.predictor = predictor or get_predictor()
        self.ranker = RecommendationRanker()
        self._now = now
        self.T = _port_types()

    # -- ideas ----------------------------------------------------------------
    def score_ideas(
        self,
        *,
        niche: str,
        language: str,
        goal: str,
        channel_name: str,
        best_recent_title: str | None,
        trends: list[dict[str, Any]],
        news: list[dict[str, Any]],
        competing_videos: list[dict[str, Any]],
    ) -> list[Any]:
        now = self._now or datetime.now(UTC)
        candidates: list[TopicSignals] = []
        for t in trends:
            topic = str(t.get("topic") or "").strip()
            if not topic:
                continue
            candidates.append(
                TopicSignals(
                    topic=topic,
                    trend_interest=t.get("interest_score", t.get("interest")),
                    trend_slope=t.get("trend_slope", t.get("slope")),
                    autocomplete_hits=t.get("autocomplete_hits"),
                    comment_questions=t.get("comment_questions"),
                    competing_videos=_relevant_videos(topic, competing_videos),
                    sources=[
                        {
                            "label": str(t.get("source") or "Google Trends"),
                            "url": str(t.get("url") or ""),
                        }
                    ],
                    signal_kind="trend",
                )
            )
        for a in news:
            headline = str(a.get("title") or "").strip()
            if not headline:
                continue
            candidates.append(
                TopicSignals(
                    topic=headline,
                    news_age_hours=_age_hours(a.get("published_at"), now),
                    competing_videos=_relevant_videos(headline, competing_videos),
                    sources=[
                        {
                            "label": str(a.get("source") or "News feed"),
                            "url": str(a.get("url") or ""),
                        }
                    ],
                    signal_kind="news",
                )
            )
        if len(candidates) < 3:
            for fb in (
                f"What nobody tells you about {niche}",
                f"The hidden story behind {niche}",
                f"Why most people misunderstand {niche}",
            ):
                candidates.append(
                    TopicSignals(
                        topic=fb, signal_kind="evergreen", competing_videos=list(competing_videos)
                    )
                )
        profile = CreatorProfile(
            niche=niche,
            language=language,
            goal=goal,
            past_titles=[best_recent_title] if best_recent_title else [],
        )
        ranked = rank_topics(candidates, profile, k=3, now=now, predictor=self.predictor)
        return [self._idea(r, channel_name) for r in ranked]

    def _idea(self, r: RankedTopic, channel_name: str) -> Any:
        T = self.T
        reasons = r.reasons[:3] or ["Fits your niche"]
        why = (
            reasons[0]
            + (f"; {reasons[1][0].lower()}{reasons[1][1:]}" if len(reasons) > 1 else "")
            + "."
        )
        title = r.topic[:1].upper() + r.topic[1:]
        return T["IdeaAssessment"](
            title=title,
            why=why,
            reasons=reasons,
            demand=T["SignalDTO"](value=round(r.demand, 2), label=signal_label(r.demand)),
            competition=T["SignalDTO"](
                value=round(r.competition, 2), label=signal_label(r.competition)
            ),
            earning=T["SignalDTO"](
                value=round(r.rpm.earning_signal, 2), label=signal_label(r.rpm.earning_signal)
            ),
            score=r.score,
            sources=[
                T["SourceDTO"](label=s.get("label", ""), url=s.get("url", ""))
                for s in r.sources
                if s.get("url")
            ],
        )

    # -- video / script analysis -------------------------------------------------
    def _assessment(
        self, virality: ViralityScore, retention: RetentionReport, title: TitleScore | None
    ) -> Any:
        ranked = self.ranker.for_video(virality, retention, title=title, k=4)
        return self.T["AnalysisAssessment"](
            overall_score=virality.overall,
            duration_s=retention.duration_s,
            breakdown=virality.breakdown(),
            strengths=virality.strengths or [{"at_s": 0, "text": "Clear, consistent delivery."}],
            fixes=[r.to_fix() for r in ranked.items],
            dropoff=retention.dropoff(),
        )

    def evaluate_video_analysis(self, features: Any) -> Any:
        title = get(features, "title")
        niche = get(features, "niche")
        # The niche is not the video's topic, so relevance is not judged here.
        title_score = score_title(title) if title else None
        retention = analyse_retention(features, title=title, predictor=self.predictor)
        virality = score_video(
            features,
            retention,
            title=title,
            niche=niche,
            packaging_score=title_score.score if title_score else None,
            predictor=self.predictor,
        )
        return self._assessment(virality, retention, title_score)

    def evaluate_script_analysis(self, features: Any) -> Any:
        title = get(features, "title")
        niche = get(features, "niche")
        windows, duration, payoff = script_summary_windows(features)
        retention = analyse_windows(
            windows, duration_s=duration, title=title, payoff=payoff, predictor=self.predictor
        )
        if get(features, "has_greeting_fluff") and not any(
            w.kind == "greeting_intro" for w in retention.weak_segments
        ):
            e = explain("greeting_intro", 0.0, min(10.0, duration))
            retention.weak_segments.insert(
                0, WeakSegment("greeting_intro", 0.0, min(10.0, duration), 0.6, e.reason, e.fix)
            )
        # The niche is not the video's topic, so relevance is not judged here.
        title_score = score_title(title) if title else None
        virality = score_script(
            "",
            retention,
            title=title,
            niche=niche,
            packaging_score=title_score.score if title_score else None,
        )
        return self._assessment(virality, retention, title_score)

    # -- thumbnails --------------------------------------------------------------
    def evaluate_thumbnail(self, features: Any) -> Any:
        result = score_thumbnail(features)
        return self.T["ThumbnailAssessment"](overall=result.overall, checks=result.check_dicts())

    # -- clips ---------------------------------------------------------------------
    def score_clips(self, features: Any, *, niche: str, language: str) -> list[Any]:
        clips = clip_candidates(features, predictor=self.predictor)
        title = (get(features, "title") or "").strip()
        tag = (
            "#" + "".join(w.capitalize() for w in niche.split()[:2] if w.isalnum()) if niche else ""
        )
        hashtags = [
            t for t in (tag if len(tag) > 1 else "#Creator", f"#{language}", "#Shorts") if t
        ]
        out = []
        for i, c in enumerate(clips, start=1):
            moment = f"the moment at {fmt_ts(c['start_s'])}"
            out.append(
                self.T["ClipAssessment"](
                    id=f"c{i}",
                    start_s=c["start_s"],
                    end_s=c["end_s"],
                    title=f"{title[:40]}: {moment}" if title else moment[:1].upper() + moment[1:],
                    hook=c["reasons"][0] if c["reasons"] else "Starts on a high-energy moment.",
                    hashtags=hashtags,
                    score=c["score"],
                )
            )
        return out


# ---------------------------------------------------------------------------
# helpers shared by the facade
# ---------------------------------------------------------------------------
def script_summary_windows(features: Any) -> tuple[list[dict[str, Any]], float, PayoffReport]:
    """Rebuild timed windows from the backend's script *summary* (no raw text)."""
    words = int(get(features, "word_count", 0) or 0)
    duration = float(get(features, "estimated_duration_s", 0.0) or words / 150 * 60 or 1.0)
    sections = [int(s) for s in (get(features, "section_word_counts", None) or []) if s] or [
        max(1, words)
    ]
    total = sum(sections)
    rep = float(get(features, "repetition_ratio", 0.0) or 0.0)
    windows: list[dict[str, Any]] = []
    t = 0.0
    for i, n in enumerate(sections):
        length = duration * n / total
        windows.append(
            {
                "start_s": round(t, 3),
                "end_s": round(t + length, 3),
                "text": str(get(features, "hook_excerpt", "") or "") if i == 0 else "",
                "is_intro": 1.0 if t < 15.0 else 0.0,
                "is_outro": 1.0 if i == len(sections) - 1 and len(sections) > 2 else 0.0,
                "has_hook_line": 1.0 if i == 0 and get(features, "has_early_hook") else 0.0,
                "repetition": 1.0 if rep > 0.12 and 0 < i < len(sections) - 1 else 0.0,
            }
        )
        t += length
    title = get(features, "title")
    overlap = float(get(features, "title_overlap_ratio", 0.0) or 0.0)
    if not title:
        status = "unknown"
    else:
        status = "on_time" if overlap >= 0.35 else "missing"
    payoff = PayoffReport(
        status=status,
        promise_words=sorted(content_words(title or "")),
        promise_stated_at_s=0.0 if title and overlap >= 0.35 else None,
        payoff_at_s=None,
        payoff_fraction=None,
        ending_has_takeaway=bool(get(features, "payoff_in_last_quarter")),
    )
    return windows, duration, payoff


def clip_candidates(
    features: Any, *, predictor: Predictor | None = None, k: int = 4
) -> list[dict[str, Any]]:
    """Score 30-45 s candidate clips with the clip model; keep the best non-overlapping ones."""
    predictor = predictor or get_predictor()
    duration = float(get(features, "duration_seconds", 0.0) or 0.0)
    if duration < 25.0:
        return []
    windows = retention_windows(features, title=get(features, "title"))
    peaks = [tuple(p) for p in (get(features, "peak_windows", None) or [])]
    motion = list(get(features, "visual_motion_windows", None) or [])
    step = float(get(features, "window_seconds", 10) or 10)

    cands: list[dict[str, Any]] = []
    for w in windows:
        start = float(w["start_s"])
        for length in (30.0, 45.0):
            end = min(duration, start + length)
            if end - start < 20.0:
                continue
            inside = [p for p in peaks if p[1] >= start and p[0] <= end]
            first_peak = [p[2] for p in peaks if p[0] <= start + 5 and p[1] >= start]
            m = motion[int(start // step) : int(end // step) + 1]
            energy = (sum(m) / len(m) / 0.08) if m else None
            pred = predictor.predict(
                "clip_scoring_model",
                {
                    "hook_strength": 0.9
                    if w.get("has_hook_line")
                    else (max(first_peak) if first_peak else None),
                    "self_contained": None,
                    "emotion": max(p[2] for p in inside) if inside else None,
                    "payoff": None,
                    "duration_fit": duration_fit(end - start),
                    "energy": min(1.0, energy) if energy is not None else None,
                },
            )
            cands.append(
                {
                    "start_s": round(start, 1),
                    "end_s": round(end, 1),
                    "score": max(0, min(100, int(round(pred.value * 100)))),
                    "reasons": pred.reasons,
                    "confidence": pred.confidence,
                }
            )
    cands.sort(key=lambda c: (-c["score"], c["start_s"]))
    chosen: list[dict[str, Any]] = []
    for c in cands:
        if all(c["end_s"] <= o["start_s"] or c["start_s"] >= o["end_s"] for o in chosen):
            chosen.append(c)
        if len(chosen) >= k:
            break
    return chosen


def get_scoring_intelligence() -> ScoringIntelligence:
    """Factory looked up by the backend adapter ``resolve_scoring_intelligence``."""
    return ScoringIntelligence()
