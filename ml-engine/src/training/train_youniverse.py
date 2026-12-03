"""Train the M2 models that public YouNiverse data can support.

Loads the records written by ``build_youniverse.py``, replaces the targets with
a rolling-baseline view ratio (the last 15 earlier videos of the same channel),
then runs ``ml_engine.training.train.train_model`` for each model. That runs
the creator x time split, the leakage checks and the rolling-origin backtest,
and only registers a model when the learned correction beats the prior.

Targets used here:
* performance_model -> log2_view_ratio (views vs the channel's recent median)
* demand_model      -> beat_baseline   (1 if the video beat that median)
* suitability_model -> beat_baseline   (proxy: the real target, average view %
                                        of each video, is private YouTube Analytics data)

Usage:
    python -m ml_engine.training.train_youniverse <records.jsonl> <registry_dir> <report.md>
        [--version 0.2.0-youniverse]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ml_engine.datasets.prepare import prepare_records
from ml_engine.datasets.split_by_creator_time import split_by_creator_time
from ml_engine.evaluation import metrics
from ml_engine.inference.predict import MODEL_CLASSES
from ml_engine.registry.model_registry import ModelRegistry
from ml_engine.training.train import load_config, train_model

TARGETS = {
    "performance_model": "log2_view_ratio",
    "demand_model": "beat_baseline",
    "suitability_model": "beat_baseline",
}


def held_out(records, config, target):
    """The same held-out rows train_model scores: later videos plus unseen channels."""
    split = split_by_creator_time(
        records,
        test_fraction=config.get("test_fraction", 0.2),
        holdout_creator_fraction=config.get("holdout_creator_fraction", 0.2),
        seed=config.get("seed", 13),
    )
    return [r for r in split.test_future + split.test_new_creators if target in r.targets]


def rank_metric(target, y, preds) -> str:
    if target == "beat_baseline":
        return f"AUC {metrics.auc(y, preds):.3f}"
    return f"Spearman {metrics.spearman(y, preds):.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("records")
    ap.add_argument("registry")
    ap.add_argument("report")
    ap.add_argument("--version", default="0.2.0-youniverse")
    args = ap.parse_args()
    t0 = time.time()

    raw = [json.loads(line) for line in open(args.records, encoding="utf-8")]
    ratio = {(r["creator_id"], r["video_id"]): r["log2_view_ratio"] for r in raw}
    records = prepare_records(raw, min_history=0)
    for rec in records:
        lr = ratio[(rec.creator_id, rec.video_id)]
        rec.targets = {"log2_view_ratio": lr, "beat_baseline": 1.0 if lr > 0 else 0.0}
    n_creators = len({r.creator_id for r in records})
    print(
        f"{len(records)} records from {n_creators} channels ({time.time() - t0:.0f}s)",
        file=sys.stderr,
    )

    config = load_config()
    for mid, target in TARGETS.items():
        config["models"][mid]["target"] = target
    registry = ModelRegistry(args.registry)

    lines = [
        "# Content Pilot M2 - training on YouNiverse",
        "",
        f"- Records: {len(records):,} videos from {n_creators:,} channels "
        f"(uploads {min(r.published_at for r in records):%Y-%m-%d} to "
        f"{max(r.published_at for r in records):%Y-%m-%d})",
        "- Split: train on earlier videos; test on later videos and on held-out channels",
        "- A model is saved only if it passes the leakage checks and beats its starting weights",
        "",
        "| Model | Target | Train rows | Test rows | Starting weights | Trained | Saved |",
        "|---|---|---|---|---|---|---|",
    ]
    details: list[str] = []
    for mid, target in TARGETS.items():
        t1 = time.time()
        out = train_model(mid, records, config, registry=registry, version=args.version)
        prior = MODEL_CLASSES[mid]()
        test = held_out(records, config, target)
        y = [r.targets[target] for r in test]
        p_prior = [prior.predict(r.row()).value for r in test]
        p_model = [out.model.predict(r.row()).value for r in test]
        lines.append(
            f"| {mid} | {target} | {out.card.n_samples:,} | {len(test):,} | "
            f"MAE {metrics.mae(y, p_prior):.3f}, {rank_metric(target, y, p_prior)} | "
            f"MAE {metrics.mae(y, p_model):.3f}, {rank_metric(target, y, p_model)} | "
            f"{'yes' if out.registered else 'no'} |"
        )
        details.append(f"- **{mid}**: {out.reason} ({time.time() - t1:.0f}s)")
        if out.registered:
            path = Path(args.registry) / mid / f"{out.card.version}.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["card"]["notes"] = (
                f"Trained on YouNiverse (CC BY 4.0) public YouTube metadata, target {target}. "
                "Starting weights plus a learned ridge correction."
            )
            path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        print(f"{mid}: registered={out.registered} {out.reason}", file=sys.stderr)

    lines += ["", "## Outcome", "", *details, ""]
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
