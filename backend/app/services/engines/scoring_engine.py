from __future__ import annotations

import hashlib
from typing import Any, Literal
from urllib.parse import quote_plus

from app.services.ports import (
    AnalysisAssessment,
    ClipAssessment,
    IdeaAssessment,
    ScriptFeatureSummary,
    SignalDTO,
    SourceDTO,
    ThumbnailAssessment,
    ThumbnailFeatureSummary,
    VideoFeatureSummary,
)


def _signal_label(value: float) -> Literal["Low", "Medium", "High"]:
    if value >= 0.68:
        return "High"
    if value >= 0.38:
        return "Medium"
    return "Low"


def _clamp_score(val: float) -> int:
    return max(0, min(100, int(round(val))))


class LocalScoringIntelligence:
    """Explainable scoring and action-selection engine until M2 modules land."""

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
    ) -> list[IdeaAssessment]:
        candidates: list[dict[str, Any]] = []

        for item in trends[:4]:
            topic = str(item.get("topic") or "").strip()
            if not topic:
                continue
            candidates.append(
                {
                    "title": self._shape_idea_title(topic, niche, language, kind="trend"),
                    "demand": float(item.get("interest_score", 0.78)),
                    "source_label": "Google Trends"
                    if "trends" in str(item.get("source", ""))
                    else "YouTube search trends",
                    "source_url": str(
                        item.get("url")
                        or f"https://trends.google.com/trends/explore?q={quote_plus(topic)}"
                    ),
                    "signal_kind": "trend",
                    "raw_topic": topic,
                }
            )

        for art in news[:3]:
            headline = str(art.get("title") or "").strip()
            if not headline:
                continue
            candidates.append(
                {
                    "title": self._shape_idea_title(headline, niche, language, kind="news"),
                    "demand": 0.74,
                    "source_label": str(art.get("source") or "News feed"),
                    "source_url": str(art.get("url") or "https://news.google.com"),
                    "signal_kind": "news",
                    "raw_topic": headline,
                }
            )

        if len(candidates) < 3:
            fallbacks = [
                f"What nobody tells you about {niche}",
                f"The hidden story behind {niche}",
                f"Why most people misunderstand {niche}",
            ]
            for fb in fallbacks:
                candidates.append(
                    {
                        "title": fb,
                        "demand": 0.68,
                        "source_label": "YouTube search",
                        "source_url": f"https://www.youtube.com/results?search_query={quote_plus(niche)}",
                        "signal_kind": "evergreen",
                        "raw_topic": fb,
                    }
                )

        # Deduplicate while keeping top candidates
        seen_titles: set[str] = set()
        scored: list[IdeaAssessment] = []
        comp_count = len(competing_videos)

        for idx, cand in enumerate(candidates):
            title = str(cand["title"])
            norm = title.lower()
            if norm in seen_titles:
                continue
            seen_titles.add(norm)

            seed = int(hashlib.sha256(f"{niche}:{norm}".encode()).hexdigest()[:6], 16)
            demand_val = round(min(0.95, max(0.45, float(cand["demand"]) - idx * 0.04)), 2)

            if comp_count > 0:
                comp_val = round(min(0.85, max(0.18, comp_count / 12.0)), 2)
            else:
                comp_val = round(0.22 + ((seed % 38) / 100.0), 2)

            niche_lower = niche.lower()
            base_rpm_signal = (
                0.76
                if any(
                    k in niche_lower
                    for k in ("finance", "tech", "ai", "business", "invest", "coding")
                )
                else 0.62
                if any(k in niche_lower for k in ("history", "education", "career", "science"))
                else 0.52
            )
            earning_val = round(min(0.92, base_rpm_signal + ((seed % 15) / 100.0)), 2)

            # Goal-aware weighting
            if goal == "earn":
                raw_score = (demand_val * 0.35 + (1.0 - comp_val) * 0.25 + earning_val * 0.40) * 100
            elif goal == "consistency":
                raw_score = (demand_val * 0.35 + (1.0 - comp_val) * 0.45 + earning_val * 0.20) * 100
            else:  # "grow"
                raw_score = (demand_val * 0.50 + (1.0 - comp_val) * 0.30 + earning_val * 0.20) * 100

            score = _clamp_score(raw_score)
            reasons = self._build_idea_reasons(
                cand=cand,
                demand=demand_val,
                competition=comp_val,
                earning=earning_val,
                niche=niche,
                best_recent_title=best_recent_title,
                comp_count=comp_count,
            )
            why = self._build_idea_why(
                demand=demand_val,
                competition=comp_val,
                earning=earning_val,
                signal_kind=str(cand["signal_kind"]),
                channel_name=channel_name,
            )

            scored.append(
                IdeaAssessment(
                    title=title,
                    why=why,
                    reasons=reasons,
                    demand=SignalDTO(value=demand_val, label=_signal_label(demand_val)),
                    competition=SignalDTO(value=comp_val, label=_signal_label(comp_val)),
                    earning=SignalDTO(value=earning_val, label=_signal_label(earning_val)),
                    score=score,
                    sources=[
                        SourceDTO(
                            label=str(cand["source_label"]),
                            url=str(cand["source_url"]),
                        )
                    ],
                )
            )
            if len(scored) >= 6:
                break

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:3]

    @staticmethod
    def _shape_idea_title(raw: str, niche: str, language: str, *, kind: str) -> str:
        clean = raw.strip().rstrip(".")
        if len(clean) > 72:
            clean = clean[:69].rsplit(" ", 1)[0]
        if kind == "news":
            return f"Why {clean} matters for {niche}" if len(clean) < 42 else clean
        if clean.lower() == niche.lower():
            return f"Why {clean} is surging right now"
        if any(clean.lower().startswith(p) for p in ("why ", "how ", "what ", "the ")):
            return clean[:1].upper() + clean[1:]
        prefix = "How " if language == "English" else "Why "
        return (
            f"{prefix}{clean} works" if len(clean.split()) <= 3 else clean[:1].upper() + clean[1:]
        )

    @staticmethod
    def _build_idea_why(
        *,
        demand: float,
        competition: float,
        earning: float,
        signal_kind: str,
        channel_name: str,
    ) -> str:
        if signal_kind == "news":
            return (
                "A timely story is driving fresh searches this week, and competition is still "
                f"light for a channel like {channel_name}."
            )
        if competition < 0.35 and demand >= 0.65:
            return (
                "Search interest is rising while recent creator coverage remains thin, giving your "
                "video room to rank quickly."
            )
        if earning >= 0.7:
            return (
                "Strong advertiser interest in this angle pairs well with steady audience "
                "curiosity."
            )
        return "Steady viewer demand aligns with your recent format, with manageable competition."

    @staticmethod
    def _build_idea_reasons(
        *,
        cand: dict[str, Any],
        demand: float,
        competition: float,
        earning: float,
        niche: str,
        best_recent_title: str | None,
        comp_count: int,
    ) -> list[str]:
        reasons: list[str] = []
        if cand["signal_kind"] == "news":
            reasons.append(f"Fresh coverage surfaced via {cand['source_label']}")
        elif demand >= 0.7:
            reasons.append(f'Rising viewer search interest around "{cand["raw_topic"][:55]}"')
        else:
            reasons.append(f"Consistent evergreen search volume in {niche}")

        if comp_count > 0:
            reasons.append(f"{comp_count} competing uploads found in recent YouTube search")
        elif competition <= 0.35:
            reasons.append("Low recent saturation from mid-sized channels in this angle")
        else:
            reasons.append("Moderate competition — clear hook and packaging will differentiate")

        if best_recent_title:
            reasons.append(
                f'Matches format cues from your recent standout "{best_recent_title[:48]}"'
            )
        elif earning >= 0.65:
            reasons.append(f"Above-average RPM potential for {niche} advertisers")
        else:
            reasons.append(f"Fits a structured explainer format for {niche}")
        return reasons

    def evaluate_video_analysis(self, features: VideoFeatureSummary) -> AnalysisAssessment:
        dur = features.duration_seconds
        has_motion = bool(features.visual_motion_windows)
        has_audio = bool(features.audio_rms_windows)

        # Hook score: check first 10s (first 2 windows)
        early_motion = (
            sum(features.visual_motion_windows[:2])
            / max(1, len(features.visual_motion_windows[:2]))
            if has_motion
            else 0.05
        )
        early_audio = (
            sum(features.audio_rms_windows[:2]) / max(1, len(features.audio_rms_windows[:2]))
            if has_audio
            else 0.06
        )
        hook_score = _clamp_score(58 + min(24, early_motion * 220) + min(18, early_audio * 140))

        # Pacing score: penalized by long static stretches and silence ratio
        static_penalty = min(30, len(features.static_stretch_windows) * 12)
        silence_penalty = min(22, features.silence_ratio * 45)
        avg_motion = (
            sum(features.visual_motion_windows) / len(features.visual_motion_windows)
            if has_motion
            else 0.04
        )
        pacing_score = _clamp_score(
            78 + min(15, avg_motion * 120) - static_penalty - silence_penalty
        )

        # Packaging score: title clarity and video aspect/length alignment
        title = (features.title or "").strip()
        if title:
            title_len = len(title)
            packaging_score = _clamp_score(
                72
                + (14 if 28 <= title_len <= 68 else 4)
                + (8 if "?" in title or any(c.isdigit() for c in title) else 0)
            )
        else:
            packaging_score = 62

        # Demand score: topic/niche alignment
        demand_score = _clamp_score(70 + (8 if title else 0))

        # Audio & visual quality
        quality_base = 64
        if features.height >= 1080:
            quality_base += 14
        elif features.height >= 720:
            quality_base += 9
        if features.has_audio:
            quality_base += 8 if features.silence_ratio < 0.25 else 2
        quality_score = _clamp_score(
            quality_base - min(12, len(features.static_stretch_windows) * 5)
        )

        overall = _clamp_score(
            hook_score * 0.25
            + pacing_score * 0.25
            + packaging_score * 0.15
            + demand_score * 0.15
            + quality_score * 0.20
        )

        breakdown = [
            {
                "key": "hook",
                "label": "Hook",
                "score": hook_score,
                "note": "Strong opening energy in the first 10 seconds."
                if hook_score >= 75
                else "The opening starts slowly; tighten the first 10 seconds.",
            },
            {
                "key": "pacing",
                "label": "Pacing",
                "score": pacing_score,
                "note": "Visual changes and delivery keep momentum moving."
                if not features.static_stretch_windows
                else (
                    f"Detected {len(features.static_stretch_windows)} slow visual "
                    "stretch(es) over 20 s."
                ),
            },
            {
                "key": "packaging",
                "label": "Title & thumbnail fit",
                "score": packaging_score,
                "note": "Title sets a clear promise."
                if title
                else "Add a planned title next time to verify promise-to-payoff fit.",
            },
            {
                "key": "demand",
                "label": "Topic demand",
                "score": demand_score,
                "note": f"Aligned with viewer interest in {features.niche}.",
            },
            {
                "key": "quality",
                "label": "Audio & visuals",
                "score": quality_score,
                "note": f"{features.width}x{features.height} video"
                + (", clear audio levels." if features.has_audio else ", no audio track detected."),
            },
        ]

        strengths: list[dict[str, Any]] = []
        fixes: list[dict[str, Any]] = []

        if hook_score >= 72:
            strengths.append({"at_s": 2, "text": "Opening grabs attention early without dead air."})
        else:
            fixes.append(
                {
                    "at_s": 0,
                    "text": "Open directly on the core tension or visual reveal within 5 seconds.",
                    "priority": 1,
                }
            )

        for idx, (start_s, end_s) in enumerate(features.static_stretch_windows[:2]):
            span_s = int(round(end_s - start_s))
            fixes.append(
                {
                    "at_s": int(round(start_s)),
                    "text": (
                        f"Low visual change for {span_s} s. "
                        "Add b-roll, cutaways, or an on-screen graphic."
                    ),
                    "priority": 1 if idx == 0 and not fixes else 2,
                }
            )

        if features.silence_ratio >= 0.25:
            fixes.append(
                {
                    "at_s": int(round(dur * 0.2)),
                    "text": (
                        "Noticeable pauses detected in audio. Tighten gaps and remove dead air."
                    ),
                    "priority": 2,
                }
            )

        if not title:
            fixes.append(
                {
                    "at_s": 5,
                    "text": (
                        "Pair this cut with a curiosity-driven title so the first 15 seconds "
                        "pay off the promise."
                    ),
                    "priority": 3,
                }
            )

        if not fixes:
            fixes.append(
                {
                    "at_s": int(round(dur * 0.65)),
                    "text": (
                        "Tease the final payoff slightly earlier so late viewers stay "
                        "through the ending."
                    ),
                    "priority": 3,
                }
            )

        # Peak moment strength
        if features.peak_windows:
            best_win = max(features.peak_windows, key=lambda w: w[2])
            if best_win[0] > 5:
                strengths.append(
                    {
                        "at_s": int(round(best_win[0])),
                        "text": "High-energy moment with strong visual and audio engagement.",
                    }
                )
        if not strengths:
            strengths.append(
                {
                    "at_s": int(round(min(dur * 0.3, 15))),
                    "text": "Consistent frame clarity and steady pacing through the core section.",
                }
            )

        dropoff = self._build_video_dropoff(features)
        return AnalysisAssessment(
            overall_score=overall,
            duration_s=dur,
            breakdown=breakdown,
            strengths=strengths,
            fixes=fixes[:4],
            dropoff=dropoff,
        )

    @staticmethod
    def _build_video_dropoff(features: VideoFeatureSummary) -> list[dict[str, Any]]:
        dur = max(1.0, features.duration_seconds)
        # Partition video into 4-7 meaningful segments based on duration
        n_segs = 4 if dur < 45 else 6 if dur < 240 else 7
        seg_len = dur / n_segs
        static_ranges = features.static_stretch_windows
        segments: list[dict[str, Any]] = []

        for idx in range(n_segs):
            start_s = round(idx * seg_len, 1)
            end_s = round(dur if idx == n_segs - 1 else (idx + 1) * seg_len, 1)
            mid_s = (start_s + end_s) / 2.0

            is_static = any(s0 <= mid_s <= s1 for (s0, s1) in static_ranges)
            win_idx = min(
                len(features.audio_rms_windows) - 1,
                int(mid_s // features.window_seconds),
            )
            quiet = (
                features.audio_rms_windows[win_idx] < 0.015
                if features.audio_rms_windows and win_idx >= 0
                else False
            )

            if idx == 0:
                motion_early = (
                    features.visual_motion_windows[0] if features.visual_motion_windows else 0.05
                )
                if motion_early < 0.015:
                    segments.append(
                        {
                            "start_s": start_s,
                            "end_s": end_s,
                            "risk": "high",
                            "reason": "Slow visual opening in first seconds",
                            "fix": "Lead with motion or the main hook immediately",
                        }
                    )
                else:
                    segments.append(
                        {
                            "start_s": start_s,
                            "end_s": end_s,
                            "risk": "low",
                            "reason": "Clear opening energy",
                            "fix": None,
                        }
                    )
            elif is_static:
                segments.append(
                    {
                        "start_s": start_s,
                        "end_s": end_s,
                        "risk": "high",
                        "reason": "Low visual change across this stretch",
                        "fix": "Insert b-roll, zoom cut, or on-screen visual",
                    }
                )
            elif quiet:
                segments.append(
                    {
                        "start_s": start_s,
                        "end_s": end_s,
                        "risk": "medium",
                        "reason": "Long pause or low vocal energy",
                        "fix": "Trim silence and tighten transitions",
                    }
                )
            elif idx == n_segs - 1:
                segments.append(
                    {
                        "start_s": start_s,
                        "end_s": end_s,
                        "risk": "medium",
                        "reason": "Late-video wrap-up can trigger early exits",
                        "fix": "Deliver payoff crisply before sign-off",
                    }
                )
            else:
                segments.append(
                    {
                        "start_s": start_s,
                        "end_s": end_s,
                        "risk": "low",
                        "reason": "Steady pacing and movement",
                        "fix": None,
                    }
                )
        return segments

    def evaluate_script_analysis(self, features: ScriptFeatureSummary) -> AnalysisAssessment:
        hook_score = 84 if features.has_early_hook else 62
        if features.has_greeting_fluff:
            hook_score -= 18
        hook_score = _clamp_score(hook_score)

        # Pacing based on length, paragraph balance, and repetition
        rep_penalty = min(28, int(features.repetition_ratio * 120))
        pacing_score = _clamp_score(82 - rep_penalty - (8 if features.sentence_count < 4 else 0))

        packaging_score = _clamp_score(
            58 + features.title_overlap_ratio * 34 if features.title else 66
        )
        demand_score = _clamp_score(74 if features.title else 68)
        quality_score = _clamp_score(
            72 + (10 if features.payoff_in_last_quarter else 0) - min(15, rep_penalty // 2)
        )

        overall = _clamp_score(
            hook_score * 0.28
            + pacing_score * 0.24
            + packaging_score * 0.18
            + demand_score * 0.12
            + quality_score * 0.18
        )

        dur = features.estimated_duration_s
        breakdown = [
            {
                "key": "hook",
                "label": "Hook",
                "score": hook_score,
                "note": "Strong opening curiosity or concrete claim."
                if hook_score >= 75
                else "Trim opening greetings and jump straight into the central question.",
            },
            {
                "key": "pacing",
                "label": "Pacing",
                "score": pacing_score,
                "note": (
                    f"~{features.word_count} words "
                    f"({int(dur // 60)}m {int(dur % 60)}s estimated spoken length)."
                ),
            },
            {
                "key": "packaging",
                "label": "Title & thumbnail fit",
                "score": packaging_score,
                "note": "Script keywords match your planned title."
                if features.title and features.title_overlap_ratio >= 0.4
                else "Reinforce your title's core promise explicitly in the opening 15 seconds.",
            },
            {
                "key": "demand",
                "label": "Topic demand",
                "score": demand_score,
                "note": f"Written for {features.niche} audience expectations.",
            },
            {
                "key": "quality",
                "label": "Audio & visuals",
                "score": quality_score,
                "note": "Strong closing payoff detected."
                if features.payoff_in_last_quarter
                else "Add a clear closing takeaway or next-watch bridge at the end.",
            },
        ]

        strengths: list[dict[str, Any]] = []
        fixes: list[dict[str, Any]] = []

        if features.has_early_hook and not features.has_greeting_fluff:
            strengths.append(
                {"at_s": 2, "text": "Hook opens with immediate tension or specificity."}
            )
        else:
            fixes.append(
                {
                    "at_s": 0,
                    "text": (
                        "Replace the opening greeting with a direct question or surprising fact "
                        "in line 1."
                    ),
                    "priority": 1,
                }
            )

        if features.repetition_ratio > 0.12:
            fixes.append(
                {
                    "at_s": int(round(dur * 0.45)),
                    "text": (
                        "Repeated phrasing detected in the middle section. Tighten redundant lines."
                    ),
                    "priority": 2,
                }
            )
        else:
            strengths.append(
                {
                    "at_s": int(round(dur * 0.4)),
                    "text": "Tight phrasing with minimal repetition across the body.",
                }
            )

        if not features.payoff_in_last_quarter:
            fixes.append(
                {
                    "at_s": int(round(dur * 0.8)),
                    "text": "Ending reads abruptly; add a crisp payoff line before your sign-off.",
                    "priority": 2,
                }
            )
        else:
            strengths.append(
                {
                    "at_s": int(round(dur * 0.85)),
                    "text": "Clear takeaway and payoff near the end of the script.",
                }
            )

        if features.title and features.title_overlap_ratio < 0.35:
            fixes.append(
                {
                    "at_s": 6,
                    "text": (
                        "Script intro drifts from the planned title keywords. "
                        "Pay off the title promise earlier."
                    ),
                    "priority": 1,
                }
            )

        dropoff: list[dict[str, Any]] = [
            {
                "start_s": 0.0,
                "end_s": round(dur * 0.15, 1),
                "risk": "high"
                if (features.has_greeting_fluff or not features.has_early_hook)
                else "low",
                "reason": "Opening greeting slows the hook"
                if features.has_greeting_fluff
                else (
                    "Hook needs sharper tension"
                    if not features.has_early_hook
                    else "Strong opening line"
                ),
                "fix": "Lead straight with the main hook"
                if (features.has_greeting_fluff or not features.has_early_hook)
                else None,
            },
            {
                "start_s": round(dur * 0.15, 1),
                "end_s": round(dur * 0.55, 1),
                "risk": "medium" if features.repetition_ratio > 0.12 else "low",
                "reason": "Some repeated explanation in middle"
                if features.repetition_ratio > 0.12
                else "Core narrative progresses cleanly",
                "fix": "Cut duplicate points" if features.repetition_ratio > 0.12 else None,
            },
            {
                "start_s": round(dur * 0.55, 1),
                "end_s": round(dur * 0.82, 1),
                "risk": "low",
                "reason": "Main explanation holds steady",
                "fix": None,
            },
            {
                "start_s": round(dur * 0.82, 1),
                "end_s": round(dur, 1),
                "risk": "low" if features.payoff_in_last_quarter else "medium",
                "reason": "Clear payoff"
                if features.payoff_in_last_quarter
                else "Payoff could hit harder",
                "fix": None
                if features.payoff_in_last_quarter
                else "Summarize key takeaway cleanly",
            },
        ]

        return AnalysisAssessment(
            overall_score=overall,
            duration_s=dur,
            breakdown=breakdown,
            strengths=strengths,
            fixes=fixes[:4],
            dropoff=dropoff,
        )

    def evaluate_thumbnail(self, features: ThumbnailFeatureSummary) -> ThumbnailAssessment:
        checks: list[dict[str, Any]] = []

        # 1. Readability on a phone
        if features.small_readability_score >= 0.52:
            read_status, read_detail = (
                "pass",
                "Key shapes and contrast hold up clearly at phone size.",
            )
            read_pts = 90
        elif features.small_readability_score >= 0.34:
            read_status = "warn"
            read_detail = "A bit busy at mobile search width (168 px). Simplify background detail."
            read_pts = 66
        else:
            read_status = "fail"
            read_detail = "Low contrast or heavy clutter makes this hard to read on a phone."
            read_pts = 38
        checks.append(
            {
                "key": "readability",
                "label": "Readable on a phone",
                "status": read_status,
                "detail": read_detail,
            }
        )

        # 2. One clear subject
        if features.center_focus_ratio >= 1.05:
            focus_status, focus_detail = (
                "pass",
                "Strong focal subject separates cleanly from the edges.",
            )
            focus_pts = 88
        elif features.center_focus_ratio >= 0.78:
            focus_status, focus_detail = (
                "warn",
                "Subject and background carry similar visual weight.",
            )
            focus_pts = 64
        else:
            focus_status, focus_detail = (
                "fail",
                "No clear central anchor; tighten framing around one subject.",
            )
            focus_pts = 40
        checks.append(
            {
                "key": "focus",
                "label": "One clear subject",
                "status": focus_status,
                "detail": focus_detail,
            }
        )

        # 3. Short text
        words_est = features.estimated_word_load
        if words_est <= 3:
            text_status = "pass"
            text_detail = (
                "Clean visual balance without heavy text overlay."
                if words_est == 0
                else (
                    f"Compact text weight (~{words_est} word cluster(s)) "
                    "works well with a short title."
                )
            )
            text_pts = 88
        elif words_est <= 6:
            text_status = "warn"
            text_detail = (
                f"Moderate text density (~{words_est} clusters). Aim for 3 bold words or fewer."
            )
            text_pts = 65
        else:
            text_status = "fail"
            text_detail = (
                f"Too many high-contrast text elements (~{words_est} clusters). "
                "Trim to 3 words max."
            )
            text_pts = 36
        checks.append(
            {
                "key": "text",
                "label": "Short text",
                "status": text_status,
                "detail": text_detail,
            }
        )

        # 4. Expressive face
        if features.face_count >= 1 and features.max_face_area_ratio >= 0.04:
            face_status = "pass"
            face_detail = "Clear, prominent face detected—great for building emotional curiosity."
            face_pts = 92
        elif features.face_count >= 1:
            face_status = "warn"
            face_detail = (
                "A face is present but small; crop slightly closer so expression reads on mobile."
            )
            face_pts = 68
        else:
            face_status = "warn"
            face_detail = (
                "No face detected. Fine for object/diagram hooks, though faces often lift CTR."
            )
            face_pts = 62
        checks.append(
            {
                "key": "face",
                "label": "Expressive face",
                "status": face_status,
                "detail": face_detail,
            }
        )

        # 5. Contrast on light and dark
        min_theme_contrast = min(features.light_bg_contrast, features.dark_bg_contrast)
        if features.contrast_spread >= 0.45 and min_theme_contrast >= 0.25:
            contrast_status = "pass"
            contrast_detail = "Strong tonal separation on both Light and Dark YouTube backgrounds."
            contrast_pts = 90
        elif features.contrast_spread >= 0.28:
            contrast_status = "warn"
            contrast_detail = (
                "Acceptable contrast, though boosting foreground separation will help it pop."
            )
            contrast_pts = 65
        else:
            contrast_status = "fail"
            contrast_detail = (
                "Low tonal range; increase brightness contrast between subject and backdrop."
            )
            contrast_pts = 38
        checks.append(
            {
                "key": "contrast",
                "label": "Stands out on light and dark",
                "status": contrast_status,
                "detail": contrast_detail,
            }
        )

        # 6. Clear of timestamp corner
        if features.bottom_right_clutter <= 0.14:
            ts_status = "pass"
            ts_detail = "Bottom-right corner is clean under YouTube's duration badge."
            ts_pts = 92
        elif features.bottom_right_clutter <= 0.24:
            ts_status = "warn"
            ts_detail = "Some detail sits in the bottom-right corner near the duration badge."
            ts_pts = 66
        else:
            ts_status = "fail"
            ts_detail = "Heavy detail or text sits under the bottom-right duration timestamp."
            ts_pts = 35
        checks.append(
            {
                "key": "timestamp",
                "label": "Clear of the timestamp",
                "status": ts_status,
                "detail": ts_detail,
            }
        )

        overall = _clamp_score(
            read_pts * 0.22
            + focus_pts * 0.18
            + text_pts * 0.18
            + face_pts * 0.12
            + contrast_pts * 0.16
            + ts_pts * 0.14
        )
        return ThumbnailAssessment(overall=overall, checks=checks)

    def score_clips(
        self,
        features: VideoFeatureSummary,
        *,
        niche: str,
        language: str,
    ) -> list[ClipAssessment]:
        dur = features.duration_seconds
        if dur < 25.0:
            return []

        clip_len = min(45.0, max(25.0, dur / 4.0))
        step = max(clip_len, (dur - clip_len) / 3.0) if dur > clip_len * 1.4 else dur

        candidates: list[tuple[float, float, float]] = []
        cursor = 0.0
        while cursor + 24.0 <= dur and len(candidates) < 5:
            end_t = min(dur, round(cursor + clip_len, 1))
            if end_t - cursor < 24.0:
                break
            win_scores = [
                score for (w0, w1, score) in features.peak_windows if w1 >= cursor and w0 <= end_t
            ]
            avg_energy = sum(win_scores) / len(win_scores) if win_scores else 0.55
            candidates.append((round(cursor, 1), end_t, avg_energy))
            cursor += step

        niche_tag = "#" + "".join(w.capitalize() for w in niche.split()[:2] if w.isalnum())
        if len(niche_tag) <= 1:
            niche_tag = "#Creator"

        title_templates = [
            (
                "The turning point nobody noticed",
                "Most people miss this detail in the first second.",
            ),
            ("Why this changes the whole story", "Watch what happens right after this setup."),
            (
                "One moment that explains everything",
                "Here is the exact breakdown in under 45 seconds.",
            ),
            ("What actually happened next", "The part everyone skips turns out to be the key."),
        ]

        clips: list[ClipAssessment] = []
        for idx, (start_s, end_s, energy) in enumerate(candidates):
            score = _clamp_score(68 + energy * 27 - idx * 3)
            base_title, hook = title_templates[idx % len(title_templates)]
            if features.title:
                title = f"{features.title[:36].strip()}: {base_title}"
            else:
                title = base_title
            clips.append(
                ClipAssessment(
                    id=f"c{idx + 1}",
                    start_s=start_s,
                    end_s=end_s,
                    title=title,
                    hook=hook,
                    hashtags=[niche_tag, f"#{language}", "#Shorts"],
                    score=score,
                )
            )

        clips.sort(key=lambda c: c.score, reverse=True)
        return clips[:4]
