from __future__ import annotations

import importlib
import logging
from typing import cast

from app.core.config import Settings
from app.services.engines.kit_generator import LocalContentKitGenerator
from app.services.engines.media_features import LocalFeatureExtractor
from app.services.engines.scoring_engine import LocalScoringIntelligence
from app.services.ports import (
    FeatureExtractorPort,
    LLMGeneratorPort,
    ScoringIntelligencePort,
)

logger = logging.getLogger(__name__)


def resolve_feature_extractor(settings: Settings | None = None) -> FeatureExtractorPort:
    """Resolve `app.features` extractor implemented by Member 1, else fallback if absent."""
    try:
        mod = importlib.import_module("app.features")
    except ModuleNotFoundError as exc:  # pragma: no cover - defensive integration hook
        if exc.name == "app.features":
            logger.debug("`app.features` package not present; using local fallback.")
            return LocalFeatureExtractor()
        raise

    factory = getattr(mod, "get_feature_extractor", None)
    if not callable(factory):
        raise RuntimeError("`app.features` must export a callable `get_feature_extractor`.")

    if settings is not None:
        return cast(FeatureExtractorPort, factory(settings))
    return cast(FeatureExtractorPort, factory())


def resolve_scoring_intelligence() -> ScoringIntelligencePort:
    """Resolve `app.intelligence`/`recommendations` if implemented by M2, else fallback."""
    try:
        mod = importlib.import_module("app.recommendations")
        factory = getattr(mod, "get_scoring_intelligence", None)
        if callable(factory):
            return cast(ScoringIntelligencePort, factory())
    except Exception as exc:  # pragma: no cover - defensive integration hook
        logger.warning(
            "M2 scoring intelligence unavailable (%s: %s); falling back to the local engine.",
            type(exc).__name__,
            exc,
        )
    return LocalScoringIntelligence()


def resolve_llm_generator() -> LLMGeneratorPort:
    """Resolve `app.llm` generator if implemented by Member 4, else fallback."""
    try:
        mod = importlib.import_module("app.llm")
        factory = getattr(mod, "get_content_kit_generator", None)
        if callable(factory):
            return cast(LLMGeneratorPort, factory())
    except Exception as exc:  # pragma: no cover - defensive integration hook
        logger.debug("Using local content-kit generator fallback: %s", exc)
    return LocalContentKitGenerator()
