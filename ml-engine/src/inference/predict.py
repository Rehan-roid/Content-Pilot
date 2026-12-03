"""Serving entry point for every M2 model.

``Predictor`` is what the intelligence modules and the backend call. It holds
one instance per model, upgraded to the latest registered artefact when a
registry is supplied, and otherwise falls back to the documented prior.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ml_engine.models import FeatureRow, Prediction, ScoringModel
from ml_engine.models.clip_scoring_model import ClipScoringModel
from ml_engine.models.demand_model import DemandModel
from ml_engine.models.performance_model import PerformanceModel
from ml_engine.models.quality_model import QualityModel
from ml_engine.models.retention_model import RetentionCurve, RetentionModel, predict_curve
from ml_engine.models.suitability_model import SuitabilityModel
from ml_engine.registry.model_registry import ModelRegistry

MODEL_CLASSES: dict[str, type[ScoringModel]] = {
    cls.model_id: cls
    for cls in (
        QualityModel,
        SuitabilityModel,
        RetentionModel,
        PerformanceModel,
        ClipScoringModel,
        DemandModel,
    )
}


class Predictor:
    def __init__(self, registry: ModelRegistry | str | Path | None = None) -> None:
        if registry is not None and not isinstance(registry, ModelRegistry):
            registry = ModelRegistry(registry)
        self.registry = registry
        self._models: dict[str, ScoringModel] = {}
        for name, cls in MODEL_CLASSES.items():
            loaded = registry.load_latest(cls) if registry else None
            self._models[name] = loaded or cls()

    def model(self, name: str) -> ScoringModel:
        try:
            return self._models[name]
        except KeyError as exc:
            raise KeyError(f"unknown model {name!r}; known: {sorted(self._models)}") from exc

    def predict(self, name: str, features: FeatureRow) -> Prediction:
        return self.model(name).predict(features)

    def predict_many(self, name: str, rows: Sequence[FeatureRow]) -> list[Prediction]:
        model = self.model(name)
        return [model.predict(r) for r in rows]

    def predict_retention(self, windows: Sequence[Mapping[str, Any]]) -> RetentionCurve:
        model = self.model(RetentionModel.model_id)
        assert isinstance(model, RetentionModel)
        return predict_curve(model, windows)

    def versions(self) -> dict[str, dict[str, Any]]:
        return {
            name: {"version": m.version, "learned": bool(m.correction and m.correction.is_fitted)}
            for name, m in self._models.items()
        }


_default: Predictor | None = None


def get_predictor() -> Predictor:
    """Process-wide default predictor (priors only unless a registry is configured)."""
    global _default
    if _default is None:
        _default = Predictor()
    return _default


def predict(name: str, features: FeatureRow) -> Prediction:
    return get_predictor().predict(name, features)
