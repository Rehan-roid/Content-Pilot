"""Shared model contract for every M2 scoring model.

Each model is a **transparent prior** — a weighted sum over normalised,
documented features — plus an optional **learned correction** (ridge
regression on the residual) fitted from real outcomes once a creator or the
backtest corpus provides them. This matches the product promise in the
research doc: scores are directional quality checks first, and get sharper as
Analytics data arrives.

Because both parts are additive, every prediction carries exact per-feature
contributions, which the explanation layer turns into human-readable reasons.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar, Literal

from ml_engine.training.trainer import RidgeRegressor, sigmoid

FeatureRow = Mapping[str, float | int | bool | None]


@dataclass(frozen=True)
class FeatureSpec:
    """A model input: how to normalise it and how much it matters.

    ``lo``/``hi`` map the raw value linearly onto [0, 1] (clipped). ``invert``
    flips the scale for "lower is better" inputs (e.g. silence ratio).
    ``weight`` is the effect of moving from the worst (0) to the best (1).
    """

    name: str
    weight: float
    lo: float = 0.0
    hi: float = 1.0
    invert: bool = False
    good: str = ""
    bad: str = ""
    #: Raw value assumed when the input is missing; ``None`` = neutral midpoint.
    default: float | None = None

    def normalise(self, raw: float) -> float:
        span = self.hi - self.lo
        n = 0.5 if span == 0 else (float(raw) - self.lo) / span
        n = min(1.0, max(0.0, n))
        return 1.0 - n if self.invert else n


@dataclass
class Prediction:
    """Model output contract (docs/api_contracts.md: *Prediction* payload)."""

    model_id: str
    version: str
    value: float
    confidence: float
    contributions: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    lower: float | None = None
    upper: float | None = None
    is_learned: bool = False
    missing_features: list[str] = field(default_factory=list)

    def top_drivers(self, k: int = 3, *, positive: bool | None = None) -> list[tuple[str, float]]:
        items = list(self.contributions.items())
        if positive is True:
            items = [i for i in items if i[1] > 0]
        elif positive is False:
            items = [i for i in items if i[1] < 0]
        return sorted(items, key=lambda kv: abs(kv[1]), reverse=True)[:k]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["value"] = round(self.value, 4)
        data["confidence"] = round(self.confidence, 3)
        data["contributions"] = {k: round(v, 4) for k, v in self.contributions.items()}
        return data


class ScoringModel:
    """Base class: transparent prior + optional learned residual correction."""

    model_id: ClassVar[str] = "base"
    version: ClassVar[str] = "0.1.0"
    link: ClassVar[Literal["identity", "logistic"]] = "identity"
    bias: ClassVar[float] = 0.5
    features: ClassVar[tuple[FeatureSpec, ...]] = ()
    value_range: ClassVar[tuple[float, float]] = (0.0, 1.0)
    #: Half-width of the uncertainty band (as a share of the range) for a bare prior.
    prior_band: ClassVar[float] = 0.15

    def __init__(self, correction: RidgeRegressor | None = None) -> None:
        self.correction = correction

    # -- feature handling -------------------------------------------------
    @classmethod
    def feature_names(cls) -> list[str]:
        return [f.name for f in cls.features]

    @classmethod
    def normalised(cls, raw: FeatureRow) -> tuple[dict[str, float], list[str]]:
        """Return the normalised row and the names of features that were missing.

        Missing inputs sit at the neutral midpoint (0.5) so they neither help
        nor hurt; they lower the confidence instead.
        """
        row: dict[str, float] = {}
        missing: list[str] = []
        for spec in cls.features:
            value = raw.get(spec.name)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                missing.append(spec.name)
                row[spec.name] = 0.5 if spec.default is None else spec.normalise(spec.default)
            else:
                row[spec.name] = spec.normalise(float(value))
        return row, missing

    # -- prediction --------------------------------------------------------
    def _prior(self, norm: Mapping[str, float]) -> tuple[float, dict[str, float]]:
        contributions = {s.name: s.weight * (norm[s.name] - 0.5) for s in self.features}
        return self.bias + sum(contributions.values()), contributions

    def _clip(self, v: float) -> float:
        lo, hi = self.value_range
        return min(hi, max(lo, v))

    def predict(self, raw: FeatureRow) -> Prediction:
        norm, missing = self.normalised(raw)
        score, contributions = self._prior(norm)
        n = 0
        learned = self.correction is not None and self.correction.is_fitted
        if learned and self.correction is not None:
            score += self.correction.predict(norm)
            for name, c in self.correction.contributions(norm).items():
                contributions[name] = contributions.get(name, 0.0) + c
            contributions["learned_offset"] = self.correction.intercept
            n = self.correction.n_samples
        value = self._clip(sigmoid(score) if self.link == "logistic" else score)

        coverage = 1.0 - len(missing) / max(1, len(self.features))
        data_share = n / (n + 40.0)
        confidence = round(coverage * (0.55 + 0.4 * data_share), 3)

        lo, hi = self.value_range
        band = (hi - lo) * self.prior_band * (1.0 - 0.5 * data_share) * (2.0 - coverage)
        pred = Prediction(
            model_id=self.model_id,
            version=self.version,
            value=value,
            confidence=confidence,
            contributions=contributions,
            lower=self._clip(value - band),
            upper=self._clip(value + band),
            is_learned=learned,
            missing_features=missing,
        )
        pred.reasons = self.explain(pred)
        return pred

    def explain(self, pred: Prediction, k: int = 3) -> list[str]:
        specs = {s.name: s for s in self.features}
        reasons: list[str] = []
        for name, contrib in pred.top_drivers(k):
            spec = specs.get(name)
            if spec is None or abs(contrib) < 1e-3:
                continue
            text = spec.good if contrib > 0 else spec.bad
            if text:
                reasons.append(text)
        return reasons

    # -- learning ------------------------------------------------------------
    def fit_correction(
        self, rows: Sequence[FeatureRow], targets: Sequence[float], *, alpha: float = 5.0
    ) -> RidgeRegressor:
        """Fit a ridge model on the residual between observed target and prior.

        For logistic-link models targets are probabilities and the residual is
        taken in logit space. Strong default regularisation keeps the learned
        part a *correction* rather than a replacement of the documented prior.
        """
        norm_rows: list[dict[str, float]] = []
        residuals: list[float] = []
        for raw, target in zip(rows, targets, strict=True):
            norm, _ = self.normalised(raw)
            prior, _ = self._prior(norm)
            t = float(target)
            if self.link == "logistic":
                t = min(1 - 1e-4, max(1e-4, t))
                t = math.log(t / (1 - t))
            norm_rows.append(norm)
            residuals.append(t - prior)
        self.correction = RidgeRegressor(alpha=alpha).fit(
            norm_rows, residuals, self.feature_names()
        )
        return self.correction

    # -- persistence -----------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "correction": self.correction.to_dict() if self.correction else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScoringModel:
        if data.get("model_id") != cls.model_id:
            raise ValueError(f"artefact is for {data.get('model_id')!r}, not {cls.model_id!r}")
        corr = data.get("correction")
        correction = RidgeRegressor.from_dict(corr) if corr else None
        return cls(correction=correction if isinstance(correction, RidgeRegressor) else None)


__all__ = ["FeatureRow", "FeatureSpec", "Prediction", "ScoringModel"]
