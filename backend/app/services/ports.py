from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass
class SignalDTO:
    value: float
    label: Literal["Low", "Medium", "High"]


@dataclass
class SourceDTO:
    label: str
    url: str


@dataclass
class IdeaAssessment:
    title: str
    why: str
    reasons: list[str]
    demand: SignalDTO
    competition: SignalDTO
    earning: SignalDTO
    score: int
    sources: list[SourceDTO]


@dataclass
class VideoFeatureSummary:
    duration_seconds: float
    width: int
    height: int
    fps: float
    has_audio: bool
    window_seconds: int
    audio_rms_windows: list[float] = field(default_factory=list)
    visual_motion_windows: list[float] = field(default_factory=list)
    silence_ratio: float = 0.0
    static_stretch_windows: list[tuple[float, float]] = field(default_factory=list)
    peak_windows: list[tuple[float, float, float]] = field(default_factory=list)
    title: str | None = None
    niche: str = "Creator education"


@dataclass
class ScriptFeatureSummary:
    word_count: int
    estimated_duration_s: float
    sentence_count: int
    has_early_hook: bool
    has_greeting_fluff: bool
    title_overlap_ratio: float
    repetition_ratio: float
    section_word_counts: list[int]
    hook_excerpt: str
    payoff_in_last_quarter: bool
    title: str | None = None
    niche: str = "Creator education"


@dataclass
class ThumbnailFeatureSummary:
    width: int
    height: int
    aspect_ratio: float
    contrast_spread: float
    light_bg_contrast: float
    dark_bg_contrast: float
    center_focus_ratio: float
    small_readability_score: float
    bottom_right_clutter: float
    face_count: int
    max_face_area_ratio: float
    text_edge_density: float
    estimated_word_load: int
    title: str | None = None


@dataclass
class AnalysisAssessment:
    overall_score: int
    duration_s: float
    breakdown: list[dict[str, Any]]
    strengths: list[dict[str, Any]]
    fixes: list[dict[str, Any]]
    dropoff: list[dict[str, Any]]


@dataclass
class ThumbnailAssessment:
    overall: int
    checks: list[dict[str, Any]]


@dataclass
class ClipAssessment:
    id: str
    start_s: float
    end_s: float
    title: str
    hook: str
    hashtags: list[str]
    score: int


@dataclass
class ContentKitDraft:
    titles: list[dict[str, Any]]
    hook: str
    outline: list[str]
    description: str
    hashtags: list[str]
    tags: list[str]
    thumbnail_concepts: list[str]
    best_time: str


class FeatureExtractorPort(Protocol):
    def extract_video_features(
        self,
        video_path: str,
        *,
        title: str | None,
        niche: str,
    ) -> VideoFeatureSummary: ...

    def extract_script_features(
        self,
        script: str,
        *,
        title: str | None,
        niche: str,
    ) -> ScriptFeatureSummary: ...

    def extract_thumbnail_features(
        self,
        image_bytes: bytes,
        *,
        title: str | None,
    ) -> ThumbnailFeatureSummary: ...


class ScoringIntelligencePort(Protocol):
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
    ) -> list[IdeaAssessment]: ...

    def evaluate_video_analysis(self, features: VideoFeatureSummary) -> AnalysisAssessment: ...

    def evaluate_script_analysis(self, features: ScriptFeatureSummary) -> AnalysisAssessment: ...

    def evaluate_thumbnail(self, features: ThumbnailFeatureSummary) -> ThumbnailAssessment: ...

    def score_clips(
        self,
        features: VideoFeatureSummary,
        *,
        niche: str,
        language: str,
    ) -> list[ClipAssessment]: ...


class LLMGeneratorPort(Protocol):
    def generate_content_kit(
        self,
        *,
        idea_title: str,
        idea_why: str,
        niche: str,
        language: str,
        goal: str,
        best_time: str,
    ) -> ContentKitDraft: ...
