"""Production-quality model: audio and visual craft of a video.

Feeds the "Audio and visual quality" part of the virality breakdown. Inputs are
M1 extraction signals (resolution, audio presence and noise, silence, static
stretches, motion); output is a 0-1 quality estimate.
"""

from __future__ import annotations

from ml_engine.models import FeatureSpec, ScoringModel


class QualityModel(ScoringModel):
    model_id = "quality_model"
    version = "0.1.0"
    bias = 0.62
    features = (
        FeatureSpec(
            "resolution_height",
            0.16,
            lo=360,
            hi=1080,
            good="Sharp resolution holds up on large screens",
            bad="Low resolution looks soft next to competing videos",
        ),
        FeatureSpec(
            "has_audio",
            0.22,
            good="Clean audio track present",
            bad="No audio track detected",
        ),
        FeatureSpec(
            "audio_noise",
            0.12,
            invert=True,
            good="Low background noise",
            bad="Background noise competes with the voice",
        ),
        FeatureSpec(
            "silence_ratio",
            0.16,
            lo=0.0,
            hi=0.4,
            invert=True,
            good="Little dead air",
            bad="Long silent gaps make the video feel slow",
        ),
        FeatureSpec(
            "static_stretch_count",
            0.14,
            lo=0,
            hi=4,
            invert=True,
            good="Frequent visual change",
            bad="Several long stretches without visual change",
        ),
        FeatureSpec(
            "avg_motion",
            0.10,
            lo=0.0,
            hi=0.08,
            good="Visual movement keeps the frame alive",
            bad="Frame is mostly static",
        ),
        FeatureSpec(
            "fps",
            0.04,
            lo=15,
            hi=30,
            good="Smooth frame rate",
            bad="Choppy frame rate",
        ),
    )
