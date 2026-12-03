"""Evaluation metrics (pure Python) for regression, classification and ranking."""

from __future__ import annotations

import math
from collections.abc import Sequence


def _check(a: Sequence[float], b: Sequence[float]) -> int:
    if len(a) != len(b) or not a:
        raise ValueError("inputs must be non-empty and the same length")
    return len(a)


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    n = _check(y_true, y_pred)
    return sum(abs(t - p) for t, p in zip(y_true, y_pred, strict=True)) / n


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    n = _check(y_true, y_pred)
    return math.sqrt(sum((t - p) ** 2 for t, p in zip(y_true, y_pred, strict=True)) / n)


def r2(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    _check(y_true, y_pred)
    mean = sum(y_true) / len(y_true)
    ss_tot = sum((t - mean) ** 2 for t in y_true)
    ss_res = sum((t - p) ** 2 for t, p in zip(y_true, y_pred, strict=True))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    n = _check(x, y)
    mx, my = sum(x) / n, sum(y) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    vx = math.sqrt(sum((a - mx) ** 2 for a in x))
    vy = math.sqrt(sum((b - my) ** 2 for b in y))
    return cov / (vx * vy) if vx > 0 and vy > 0 else 0.0


def rankdata(values: Sequence[float]) -> list[float]:
    """Average ranks (1-based), ties share the mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    _check(x, y)
    return pearson(rankdata(x), rankdata(y))


def auc(labels: Sequence[int | bool], scores: Sequence[float]) -> float:
    """ROC AUC via the Mann-Whitney U statistic."""
    _check([float(v) for v in labels], scores)
    ranks = rankdata(scores)
    pos = [r for r, lbl in zip(ranks, labels, strict=True) if lbl]
    n_pos, n_neg = len(pos), len(labels) - len(pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return (sum(pos) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def brier(labels: Sequence[int | bool], probs: Sequence[float]) -> float:
    n = _check([float(v) for v in labels], probs)
    return sum((float(bool(y)) - p) ** 2 for y, p in zip(labels, probs, strict=True)) / n


def log_loss(labels: Sequence[int | bool], probs: Sequence[float], eps: float = 1e-12) -> float:
    n = _check([float(v) for v in labels], probs)
    total = 0.0
    for y, p in zip(labels, probs, strict=True):
        p = min(1 - eps, max(eps, p))
        total += -math.log(p) if y else -math.log(1 - p)
    return total / n


def directional_accuracy(
    y_true: Sequence[float], y_pred: Sequence[float], pivot: float = 0.0
) -> float:
    """Share of cases where prediction and truth fall on the same side of ``pivot``."""
    n = _check(y_true, y_pred)
    return sum((t > pivot) == (p > pivot) for t, p in zip(y_true, y_pred, strict=True)) / n


def precision_at_k(relevant: Sequence[bool], k: int) -> float:
    top = list(relevant)[:k]
    return sum(bool(r) for r in top) / k if k > 0 else 0.0


def ndcg_at_k(gains_in_ranked_order: Sequence[float], k: int) -> float:
    def dcg(gains: Sequence[float]) -> float:
        return sum(g / math.log2(i + 2) for i, g in enumerate(list(gains)[:k]))

    ideal = dcg(sorted(gains_in_ranked_order, reverse=True))
    return dcg(gains_in_ranked_order) / ideal if ideal > 0 else 0.0


def interval_coverage(
    y_true: Sequence[float], lower: Sequence[float], upper: Sequence[float]
) -> float:
    n = _check(y_true, lower)
    return sum(lo <= t <= hi for t, lo, hi in zip(y_true, lower, upper, strict=True)) / n
