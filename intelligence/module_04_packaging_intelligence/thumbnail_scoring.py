"""Module 04 (M2 part) — thumbnail scoring against the five research criteria.

Inputs are the image metrics M1 extracts (``ai-engine/vision/thumbnail_metrics``
or the backend ``ThumbnailFeatureSummary``). Each criterion is scored on a
continuous ramp, mapped to pass / warn / fail, and explained:

1. Readability at small size   2. Visual focus      3. Text load
4. Faces and emotion           5. Contrast on light and dark UI
6. Bottom-right corner clear of the duration badge
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ml_engine.features.training_feature_builder import field as get

RUBRIC = "thumbnail_checks@0.1.0"


def ramp(x: float, bad: float, good: float) -> float:
    """0 at ``bad``, 1 at ``good``, linear between (works in either direction)."""
    if good == bad:
        return 1.0 if x >= good else 0.0
    return min(1.0, max(0.0, (x - bad) / (good - bad)))


@dataclass
class ThumbnailCheck:
    key: str
    label: str
    status: str
    detail: str
    points: float


@dataclass
class ThumbnailScore:
    overall: int
    checks: list[ThumbnailCheck] = field(default_factory=list)
    rubric: str = RUBRIC

    def check_dicts(self) -> list[dict[str, Any]]:
        """Backend/frontend shape: ``[{key, label, status, detail}]``."""
        return [
            {"key": c.key, "label": c.label, "status": c.status, "detail": c.detail}
            for c in self.checks
        ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_WEIGHTS = {
    "readability": 0.22,
    "focus": 0.18,
    "text": 0.18,
    "face": 0.12,
    "contrast": 0.16,
    "timestamp": 0.14,
}


def _status(points: float) -> str:
    return "pass" if points >= 0.75 else "warn" if points >= 0.45 else "fail"


def score_thumbnail(features: Any) -> ThumbnailScore:
    f = lambda name, default=0.0: float(get(features, name, default) or default)  # noqa: E731
    checks: list[ThumbnailCheck] = []

    def add(key: str, label: str, pts: float, details: tuple[str, str, str]) -> None:
        status = _status(pts)
        detail = details[0] if status == "pass" else details[1] if status == "warn" else details[2]
        checks.append(ThumbnailCheck(key, label, status, detail, round(pts, 3)))

    add(
        "readability",
        "Readable on a phone",
        ramp(f("small_readability_score"), 0.2, 0.55),
        (
            "Key shapes and contrast hold up at phone size.",
            "A bit busy at mobile size (168 px wide). Simplify the background.",
            "Hard to read on a phone: low contrast or heavy clutter.",
        ),
    )
    add(
        "focus",
        "One clear subject",
        ramp(f("center_focus_ratio", 1.0), 0.7, 1.1),
        (
            "One subject clearly stands out.",
            "Subject and background carry similar visual weight.",
            "No clear subject; tighten the framing around one thing.",
        ),
    )
    words = int(f("estimated_word_load"))
    add(
        "text",
        "Short text",
        ramp(words, 8, 3) if words > 0 else 1.0,
        (
            "Little or no text; the image does the work."
            if words == 0
            else f"About {words} word(s): easy to read.",
            f"About {words} words of text; aim for 3 bold words or fewer.",
            f"Too much text (about {words} words); cut to 3 words max.",
        ),
    )
    faces = int(f("face_count"))
    face_pts = ramp(f("max_face_area_ratio"), 0.01, 0.05) if faces else 0.55
    add(
        "face",
        "Expressive face",
        face_pts,
        (
            "A clear, prominent face: good for emotional curiosity.",
            "No face detected. Fine for object or diagram hooks, but faces often lift clicks."
            if not faces
            else "The face is small; crop closer so the expression reads on mobile.",
            "The face is tiny; crop much closer.",
        ),
    )
    contrast = min(
        ramp(f("contrast_spread"), 0.2, 0.45),
        ramp(min(f("light_bg_contrast"), f("dark_bg_contrast")), 0.1, 0.25),
    )
    add(
        "contrast",
        "Stands out on light and dark",
        contrast,
        (
            "Strong separation on both light and dark YouTube themes.",
            "Acceptable contrast; boosting foreground separation will help it pop.",
            "Low tonal range; increase contrast between subject and background.",
        ),
    )
    add(
        "timestamp",
        "Clear of the timestamp",
        ramp(f("bottom_right_clutter"), 0.3, 0.12),
        (
            "The bottom-right corner is clear of the duration badge.",
            "Some detail sits near the bottom-right duration badge.",
            "Important detail sits under the duration badge; move it.",
        ),
    )

    overall = sum(_WEIGHTS[c.key] * (30 + 70 * c.points) for c in checks)
    return ThumbnailScore(max(0, min(100, int(round(overall)))), checks)
