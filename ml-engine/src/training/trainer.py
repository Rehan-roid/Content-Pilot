"""Dependency-free learners used to fit model corrections.

Two estimators cover the M2 needs:

* :class:`RidgeRegressor` — closed-form ridge regression on standardised
  features (normal equations solved by Gauss-Jordan elimination). Used for
  continuous targets such as retention percentage or log view ratio.
* :class:`LogisticClassifier` — L2-regularised logistic regression trained by
  full-batch gradient descent. Used for binary targets such as "beat the
  creator's baseline" or "viewer dropped in this window".

Both serialise to plain JSON-compatible dicts (no pickle — weights must never
be an executable artefact; see the root .gitignore).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

Row = Mapping[str, float]


def _standardise(
    rows: Sequence[Row], names: Sequence[str]
) -> tuple[list[list[float]], list[float], list[float]]:
    n = len(rows)
    means = [sum(float(r.get(f, 0.0)) for r in rows) / n for f in names]
    stds: list[float] = []
    for j, f in enumerate(names):
        var = sum((float(r.get(f, 0.0)) - means[j]) ** 2 for r in rows) / n
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    matrix = [
        [(float(r.get(f, 0.0)) - means[j]) / stds[j] for j, f in enumerate(names)] for r in rows
    ]
    return matrix, means, stds


def solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve ``a @ x = b`` by Gauss-Jordan elimination with partial pivoting."""
    size = len(b)
    aug = [list(map(float, a[i])) + [float(b[i])] for i in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("singular system; increase the ridge penalty")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(size):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                aug[r] = [rv - factor * cv for rv, cv in zip(aug[r], aug[col], strict=True)]
    return [aug[i][size] for i in range(size)]


@dataclass
class _LinearBase:
    feature_names: list[str] = field(default_factory=list)
    coefficients: list[float] = field(default_factory=list)
    intercept: float = 0.0
    means: list[float] = field(default_factory=list)
    stds: list[float] = field(default_factory=list)
    alpha: float = 1.0
    n_samples: int = 0

    @property
    def is_fitted(self) -> bool:
        return bool(self.feature_names)

    def _z(self, row: Row) -> list[float]:
        return [
            (float(row.get(f, 0.0)) - self.means[j]) / self.stds[j]
            for j, f in enumerate(self.feature_names)
        ]

    def decision(self, row: Row) -> float:
        return self.intercept + sum(
            c * z for c, z in zip(self.coefficients, self._z(row), strict=True)
        )

    def contributions(self, row: Row) -> dict[str, float]:
        """Exact additive contribution of each feature relative to the training mean.

        For a linear model this *is* the SHAP value under feature independence.
        """
        return {
            f: c * z
            for f, c, z in zip(self.feature_names, self.coefficients, self._z(row), strict=True)
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": type(self).__name__,
            "feature_names": list(self.feature_names),
            "coefficients": list(self.coefficients),
            "intercept": self.intercept,
            "means": list(self.means),
            "stds": list(self.stds),
            "alpha": self.alpha,
            "n_samples": self.n_samples,
        }

    @staticmethod
    def from_dict(data: Mapping[str, Any]) -> _LinearBase:
        target: type[_LinearBase] = (
            LogisticClassifier if data.get("kind") == "LogisticClassifier" else RidgeRegressor
        )
        return target(
            feature_names=list(data["feature_names"]),
            coefficients=[float(c) for c in data["coefficients"]],
            intercept=float(data["intercept"]),
            means=[float(m) for m in data["means"]],
            stds=[float(s) for s in data["stds"]],
            alpha=float(data.get("alpha", 1.0)),
            n_samples=int(data.get("n_samples", 0)),
        )


@dataclass
class RidgeRegressor(_LinearBase):
    """Ridge regression; the intercept is not penalised."""

    def fit(
        self, rows: Sequence[Row], targets: Sequence[float], names: Sequence[str]
    ) -> RidgeRegressor:
        if not rows or len(rows) != len(targets):
            raise ValueError("rows and targets must be non-empty and the same length")
        x, self.means, self.stds = _standardise(rows, names)
        self.feature_names = list(names)
        y_mean = sum(float(t) for t in targets) / len(targets)
        yc = [float(t) - y_mean for t in targets]
        p = len(names)
        xtx = [[sum(r[i] * r[j] for r in x) for j in range(p)] for i in range(p)]
        for i in range(p):
            xtx[i][i] += self.alpha
        xty = [sum(r[i] * yv for r, yv in zip(x, yc, strict=True)) for i in range(p)]
        self.coefficients = solve_linear_system(xtx, xty) if p else []
        self.intercept = y_mean
        self.n_samples = len(rows)
        return self

    def predict(self, row: Row) -> float:
        return self.decision(row)


def sigmoid(v: float) -> float:
    """Numerically stable logistic function."""
    if v >= 0:
        return 1.0 / (1.0 + math.exp(-v))
    e = math.exp(v)
    return e / (1.0 + e)


@dataclass
class LogisticClassifier(_LinearBase):
    """L2-regularised logistic regression (full-batch gradient descent)."""

    learning_rate: float = 0.5
    max_iter: int = 500
    tol: float = 1e-7

    def fit(
        self, rows: Sequence[Row], labels: Sequence[int | bool], names: Sequence[str]
    ) -> LogisticClassifier:
        if not rows or len(rows) != len(labels):
            raise ValueError("rows and labels must be non-empty and the same length")
        x, self.means, self.stds = _standardise(rows, names)
        self.feature_names = list(names)
        y = [1.0 if bool(v) else 0.0 for v in labels]
        n, p = len(x), len(names)
        w = [0.0] * p
        prior = min(max(sum(y) / n, 1e-3), 1 - 1e-3)
        b = math.log(prior / (1 - prior))
        prev_loss = float("inf")
        for _ in range(self.max_iter):
            probs = [sigmoid(b + sum(wj * xj for wj, xj in zip(w, r, strict=True))) for r in x]
            err = [pv - yv for pv, yv in zip(probs, y, strict=True)]
            grad_w = [
                sum(e * r[j] for e, r in zip(err, x, strict=True)) / n + self.alpha * w[j] / n
                for j in range(p)
            ]
            grad_b = sum(err) / n
            w = [wj - self.learning_rate * gj for wj, gj in zip(w, grad_w, strict=True)]
            b -= self.learning_rate * grad_b
            loss = (
                -sum(
                    yv * math.log(max(pv, 1e-12)) + (1 - yv) * math.log(max(1 - pv, 1e-12))
                    for pv, yv in zip(probs, y, strict=True)
                )
                / n
            )
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss
        self.coefficients, self.intercept, self.n_samples = w, b, n
        return self

    def predict_proba(self, row: Row) -> float:
        return sigmoid(self.decision(row))
