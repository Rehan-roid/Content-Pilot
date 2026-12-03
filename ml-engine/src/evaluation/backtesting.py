"""Rolling-origin backtests against public videos with known performance.

The research doc: "Backtest against public videos with known performance
before showing a number with confidence." Each fold trains the learned
correction on everything published before a cutoff and scores the next slice,
and every fold is compared with the bare prior so we only ship a learned
correction that actually beats it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ml_engine.datasets.prepare import VideoRecord
from ml_engine.evaluation import metrics
from ml_engine.models import ScoringModel


@dataclass
class FoldResult:
    fold: int
    n_train: int
    n_test: int
    learned: dict[str, float]
    prior_only: dict[str, float]


@dataclass
class BacktestReport:
    model_id: str
    target: str
    folds: list[FoldResult] = field(default_factory=list)

    def mean(self, which: str = "learned") -> dict[str, float]:
        if not self.folds:
            return {}
        keys = getattr(self.folds[0], which).keys()
        return {k: sum(getattr(f, which)[k] for f in self.folds) / len(self.folds) for k in keys}

    @property
    def learned_beats_prior(self) -> bool:
        learned, prior = self.mean("learned"), self.mean("prior_only")
        return bool(learned) and learned.get("mae", 1e9) < prior.get("mae", 1e9)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "target": self.target,
            "folds": [f.__dict__ for f in self.folds],
            "mean_learned": self.mean("learned"),
            "mean_prior_only": self.mean("prior_only"),
            "learned_beats_prior": self.learned_beats_prior,
        }


def _score(y: Sequence[float], p: Sequence[float]) -> dict[str, float]:
    out = {"mae": metrics.mae(y, p), "rmse": metrics.rmse(y, p)}
    if len(y) >= 3:
        out["spearman"] = metrics.spearman(y, p)
    return out


def rolling_origin_backtest(
    records: Sequence[VideoRecord],
    model_factory: Callable[[], ScoringModel],
    *,
    target: str,
    n_folds: int = 4,
    min_train: int = 20,
    alpha: float = 5.0,
) -> BacktestReport:
    usable = sorted((r for r in records if target in r.targets), key=lambda r: r.published_at)
    report = BacktestReport(model_id=model_factory().model_id, target=target)
    if len(usable) < min_train + n_folds:
        return report
    test_size = max(1, (len(usable) - min_train) // n_folds)
    for fold in range(n_folds):
        split = min_train + fold * test_size
        train, test = usable[:split], usable[split : split + test_size]
        if not test:
            break
        prior = model_factory()
        learned = model_factory()
        learned.fit_correction(
            [r.row() for r in train], [r.targets[target] for r in train], alpha=alpha
        )
        y = [r.targets[target] for r in test]
        report.folds.append(
            FoldResult(
                fold=fold,
                n_train=len(train),
                n_test=len(test),
                learned=_score(y, [learned.predict(r.row()).value for r in test]),
                prior_only=_score(y, [prior.predict(r.row()).value for r in test]),
            )
        )
    return report
