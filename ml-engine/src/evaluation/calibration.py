"""Probability calibration: reliability curves, ECE, Platt and isotonic scaling.

A "70 % chance this beats your average" must come true about 70 % of the time
before the product shows it with confidence.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from ml_engine.training.trainer import LogisticClassifier


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_predicted: float
    observed_rate: float


def reliability_curve(
    probs: Sequence[float], labels: Sequence[int | bool], n_bins: int = 10
) -> list[ReliabilityBin]:
    bins: list[ReliabilityBin] = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idx:
            continue
        bins.append(
            ReliabilityBin(
                lo,
                hi,
                len(idx),
                sum(probs[i] for i in idx) / len(idx),
                sum(bool(labels[i]) for i in idx) / len(idx),
            )
        )
    return bins


def expected_calibration_error(
    probs: Sequence[float], labels: Sequence[int | bool], n_bins: int = 10
) -> float:
    n = len(probs)
    return (
        sum(
            b.count / n * abs(b.mean_predicted - b.observed_rate)
            for b in reliability_curve(probs, labels, n_bins)
        )
        if n
        else 0.0
    )


@dataclass
class PlattScaler:
    """Logistic recalibration of raw scores: p' = sigmoid(a * logit(p) + b)."""

    model: LogisticClassifier = field(default_factory=lambda: LogisticClassifier(alpha=0.1))

    @staticmethod
    def _logit(p: float) -> float:
        p = min(1 - 1e-6, max(1e-6, p))
        return math.log(p / (1 - p))

    def fit(self, probs: Sequence[float], labels: Sequence[int | bool]) -> PlattScaler:
        self.model.fit([{"logit": self._logit(p)} for p in probs], labels, ["logit"])
        return self

    def transform(self, p: float) -> float:
        return self.model.predict_proba({"logit": self._logit(p)})


@dataclass
class IsotonicCalibrator:
    """Pool-adjacent-violators isotonic regression; monotone, non-parametric."""

    thresholds: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)

    def fit(self, scores: Sequence[float], labels: Sequence[int | bool]) -> IsotonicCalibrator:
        pairs = sorted(zip(scores, (float(bool(y)) for y in labels), strict=True))
        blocks: list[list[float]] = []  # [sum_y, count, max_score]
        for s, y in pairs:
            blocks.append([y, 1.0, s])
            while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
                y2, c2, s2 = blocks.pop()
                blocks[-1][0] += y2
                blocks[-1][1] += c2
                blocks[-1][2] = s2
        self.thresholds = [b[2] for b in blocks]
        self.values = [b[0] / b[1] for b in blocks]
        return self

    def transform(self, score: float) -> float:
        if not self.thresholds:
            return score
        for t, v in zip(self.thresholds, self.values, strict=True):
            if score <= t:
                return v
        return self.values[-1]
