"""Guards against the classic ways creator-performance models cheat."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ml_engine.datasets.prepare import VideoRecord
from ml_engine.evaluation.metrics import pearson

#: Signals only observable *after* publishing. A pre-publish model must not see them.
POST_PUBLISH_FEATURES = frozenset(
    {
        "views",
        "likes",
        "comments",
        "shares",
        "ctr",
        "impressions",
        "watch_time",
        "avg_view_pct",
        "avg_view_duration",
        "subscribers_gained",
        "retention",
        "dislikes",
        "revenue",
        "rpm",
        "cpm",
    }
)


@dataclass
class LeakageReport:
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def check_creator_overlap(train: Sequence[VideoRecord], test: Sequence[VideoRecord]) -> list[str]:
    shared = {r.creator_id for r in train} & {r.creator_id for r in test}
    return [f"{len(shared)} creator(s) appear in both train and test"] if shared else []


def check_temporal_order(train: Sequence[VideoRecord], test: Sequence[VideoRecord]) -> list[str]:
    if not train or not test:
        return []
    latest_train = max(r.published_at for r in train)
    earliest_test = min(r.published_at for r in test)
    if latest_train >= earliest_test:
        return [
            f"training data ({latest_train.isoformat()}) overlaps test period "
            f"({earliest_test.isoformat()})"
        ]
    return []


def check_forbidden_features(feature_names: Sequence[str]) -> list[str]:
    bad = sorted(
        n
        for n in feature_names
        if n.lower() in POST_PUBLISH_FEATURES or n.lower().startswith(("outcome_", "actual_"))
    )
    return [f"post-publish signal used as a feature: {n}" for n in bad]


def check_target_proxies(
    records: Sequence[VideoRecord], target: str, threshold: float = 0.95
) -> list[str]:
    """Flag any feature that is almost perfectly correlated with the target."""
    usable = [r for r in records if target in r.targets]
    if len(usable) < 5:
        return []
    names = sorted({k for r in usable for k in r.features})
    y = [r.targets[target] for r in usable]
    out = []
    for name in names:
        x = [r.features.get(name, 0.0) for r in usable]
        corr = abs(pearson(x, y))
        if corr >= threshold:
            out.append(f"feature {name!r} correlates {corr:.2f} with target {target!r}")
    return out


def run_all(
    train: Sequence[VideoRecord],
    test: Sequence[VideoRecord],
    *,
    target: str,
    expect_new_creators: bool = False,
) -> LeakageReport:
    report = LeakageReport()
    names = sorted({k for r in [*train, *test] for k in r.features})
    report.problems += check_forbidden_features(names)
    report.problems += check_temporal_order(train, test) if not expect_new_creators else []
    overlap = check_creator_overlap(train, test)
    (report.problems if expect_new_creators else report.warnings).extend(overlap)
    report.problems += check_target_proxies(train, target)
    return report
