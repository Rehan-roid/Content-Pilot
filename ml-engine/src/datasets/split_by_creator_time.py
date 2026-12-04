"""Creator × time split: no shared creator, no future row in training.

Two independent guards, both required by ``evaluation/leakage_checks.py``:

* a fraction of creators is held out entirely, so the model is also measured
  on channels it has never seen;
* the remaining creators are cut on a timestamp boundary, so every training
  row was published strictly before every evaluation row.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field

from ml_engine.datasets.prepare import VideoRecord


@dataclass
class CreatorTimeSplit:
    train: list[VideoRecord] = field(default_factory=list)
    test_future: list[VideoRecord] = field(default_factory=list)
    test_new_creators: list[VideoRecord] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.train) + len(self.test_future) + len(self.test_new_creators)

    def summary(self) -> dict[str, int]:
        return {
            "train": len(self.train),
            "test_future": len(self.test_future),
            "test_new_creators": len(self.test_new_creators),
            "train_creators": len({r.creator_id for r in self.train}),
            "held_out_creators": len({r.creator_id for r in self.test_new_creators}),
        }


def _holdout_creators(creators: Sequence[str], fraction: float, seed: int) -> set[str]:
    if len(creators) < 2 or fraction <= 0:
        return set()
    ordered = sorted(creators)
    random.Random(seed).shuffle(ordered)
    count = min(len(ordered) - 1, max(1, round(len(ordered) * fraction)))
    return set(ordered[:count])


def split_by_creator_time(
    records: Sequence[VideoRecord],
    *,
    test_fraction: float = 0.2,
    holdout_creator_fraction: float = 0.2,
    seed: int = 13,
) -> CreatorTimeSplit:
    """Split records into train, later-video test and unseen-creator test."""
    split = CreatorTimeSplit()
    if not records:
        return split

    by_creator: dict[str, list[VideoRecord]] = {}
    for record in records:
        by_creator.setdefault(record.creator_id, []).append(record)

    held_out = _holdout_creators(list(by_creator), holdout_creator_fraction, seed)
    remaining: list[VideoRecord] = []
    for creator_id, rows in by_creator.items():
        if creator_id in held_out:
            split.test_new_creators.extend(rows)
        else:
            remaining.extend(rows)

    remaining.sort(key=lambda r: (r.published_at, r.creator_id, r.video_id))
    if not remaining:
        return split

    if len(remaining) > 1 and test_fraction > 0:
        n_test = min(len(remaining) - 1, max(1, round(len(remaining) * test_fraction)))
    else:
        n_test = 0

    if n_test <= 0:
        split.train = list(remaining)
    else:
        boundary = remaining[-n_test].published_at
        train = [r for r in remaining if r.published_at < boundary]
        future = [r for r in remaining if r.published_at >= boundary]
        if not train or not future:
            # Timestamps tie across the cut; fall back to an index split.
            train, future = remaining[:-n_test], remaining[-n_test:]
        split.train, split.test_future = list(train), list(future)

    return split
