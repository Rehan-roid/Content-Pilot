"""Train, backtest, leakage-check and register a model correction.

    python -m ml_engine.training.train --model performance_model \
        --data ml-engine/data/processed --config ml-engine/configs/training.json

A correction is registered only when the leakage checks pass and the
backtest shows it beats the bare prior; otherwise the prior keeps serving.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml_engine.datasets.collect import collect_records
from ml_engine.datasets.prepare import VideoRecord, prepare_records
from ml_engine.datasets.split_by_creator_time import split_by_creator_time
from ml_engine.datasets.validate import validate_records
from ml_engine.evaluation import metrics
from ml_engine.evaluation.backtesting import BacktestReport, rolling_origin_backtest
from ml_engine.evaluation.leakage_checks import LeakageReport, run_all
from ml_engine.inference.predict import MODEL_CLASSES
from ml_engine.models import ScoringModel
from ml_engine.registry.model_registry import ModelCard, ModelRegistry, fingerprint

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "training.json"


@dataclass
class TrainingOutcome:
    model: ScoringModel
    card: ModelCard
    backtest: BacktestReport
    leakage: LeakageReport
    registered: bool
    reason: str


def load_config(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or DEFAULT_CONFIG).read_text(encoding="utf-8"))


def train_model(
    model_id: str,
    records: list[VideoRecord],
    config: dict[str, Any],
    *,
    registry: ModelRegistry | None = None,
    version: str | None = None,
) -> TrainingOutcome:
    cls = MODEL_CLASSES[model_id]
    mcfg = config["models"][model_id]
    target, alpha = mcfg["target"], float(mcfg.get("alpha", 5.0))

    split = split_by_creator_time(
        records,
        test_fraction=config.get("test_fraction", 0.2),
        holdout_creator_fraction=config.get("holdout_creator_fraction", 0.2),
        seed=config.get("seed", 13),
    )
    leakage = run_all(split.train, split.test_future, target=target)
    backtest = rolling_origin_backtest(
        split.train,
        cls,
        target=target,
        n_folds=config.get("n_folds", 4),
        min_train=config.get("min_train", 20),
        alpha=alpha,
    )

    train = [r for r in split.train if target in r.targets]
    model = cls()
    test = [r for r in split.test_future + split.test_new_creators if target in r.targets]
    card = ModelCard(
        model_id=model_id,
        version=version or f"{cls.version}+{fingerprint(r.video_id for r in train)[:8]}",
        n_samples=len(train),
        dataset_fingerprint=fingerprint((r.creator_id, r.video_id) for r in train),
    )
    if not train:
        return TrainingOutcome(model, card, backtest, leakage, False, "no rows with target")

    model.fit_correction([r.row() for r in train], [r.targets[target] for r in train], alpha=alpha)
    if test:
        y = [r.targets[target] for r in test]
        card.metrics = {
            "mae": metrics.mae(y, [model.predict(r.row()).value for r in test]),
            "n_test": float(len(test)),
        }
        card.baseline_metrics = {
            "mae": metrics.mae(y, [cls().predict(r.row()).value for r in test])
        }

    if not leakage.ok:
        return TrainingOutcome(model, card, backtest, leakage, False, "; ".join(leakage.problems))
    if backtest.folds and not backtest.learned_beats_prior:
        return TrainingOutcome(model, card, backtest, leakage, False, "does not beat the prior")
    registered = False
    if registry is not None:
        registry.register(model, card)
        registered = True
    return TrainingOutcome(model, card, backtest, leakage, registered, "ok")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(MODEL_CLASSES))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--registry", type=Path, default=None)
    args = parser.parse_args(argv)

    raw = collect_records(args.data)
    report = validate_records(raw)
    clean = [r for i, r in enumerate(raw) if i not in report.bad_rows]
    outcome = train_model(
        args.model,
        prepare_records(clean),
        load_config(args.config),
        registry=ModelRegistry(args.registry) if args.registry else ModelRegistry(),
    )
    print(
        json.dumps(
            {
                "validation": report.summary(),
                "registered": outcome.registered,
                "reason": outcome.reason,
                "card": outcome.card.__dict__,
                "backtest": outcome.backtest.to_dict(),
                "leakage": {
                    "problems": outcome.leakage.problems,
                    "warnings": outcome.leakage.warnings,
                },
            },
            indent=2,
            default=str,
        )
    )
    return 0 if outcome.registered else 1


if __name__ == "__main__":
    raise SystemExit(main())
