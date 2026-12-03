"""Shapley-value explanations without the ``shap`` dependency.

For the additive M2 models contributions are already exact, but any future
non-linear model can be explained the same way: :func:`shapley_values`
computes exact Shapley values by subset enumeration for up to
``exact_limit`` features and falls back to seeded permutation sampling above
that. :func:`global_importance` averages absolute values across a dataset.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Mapping, Sequence

from ml_engine.models import FeatureRow, ScoringModel

Fn = Callable[[Mapping[str, float]], float]


def _blend(
    x: Mapping[str, float], base: Mapping[str, float], present: set[str]
) -> dict[str, float]:
    return {k: (x[k] if k in present else base[k]) for k in base}


def shapley_values(
    f: Fn,
    x: Mapping[str, float],
    baseline: Mapping[str, float],
    *,
    exact_limit: int = 10,
    n_permutations: int = 200,
    seed: int = 7,
) -> dict[str, float]:
    names = list(baseline)
    p = len(names)
    phi = dict.fromkeys(names, 0.0)
    if p == 0:
        return phi
    if p <= exact_limit:
        cache: dict[frozenset[str], float] = {}

        def v(s: frozenset[str]) -> float:
            if s not in cache:
                cache[s] = f(_blend(x, baseline, set(s)))
            return cache[s]

        for name in names:
            others = [n for n in names if n != name]
            for size in range(p):
                w = math.factorial(size) * math.factorial(p - size - 1) / math.factorial(p)
                for subset in itertools.combinations(others, size):
                    s = frozenset(subset)
                    phi[name] += w * (v(s | {name}) - v(s))
        return phi

    rng = random.Random(seed)
    for _ in range(n_permutations):
        order = names[:]
        rng.shuffle(order)
        present: set[str] = set()
        prev = f(_blend(x, baseline, present))
        for name in order:
            present.add(name)
            cur = f(_blend(x, baseline, present))
            phi[name] += (cur - prev) / n_permutations
            prev = cur
    return phi


def explain_model_prediction(
    model: ScoringModel, raw: FeatureRow, baseline_raw: FeatureRow | None = None
) -> dict[str, float]:
    """Shapley values of ``model.predict(raw).value`` against a baseline input.

    Works in normalised feature space so missing inputs behave exactly as in
    the model (neutral midpoint).
    """
    x, _ = model.normalised(raw)
    base = model.normalised(baseline_raw)[0] if baseline_raw else dict.fromkeys(x, 0.5)

    names = model.feature_names()

    def f(row: Mapping[str, float]) -> float:
        # Map normalised values back to raw space via each spec's range.
        raw_row: dict[str, float] = {}
        for spec in model.features:
            n = row[spec.name]
            n = 1.0 - n if spec.invert else n
            raw_row[spec.name] = spec.lo + n * (spec.hi - spec.lo)
        return model.predict(raw_row).value

    return shapley_values(f, {k: x[k] for k in names}, {k: base[k] for k in names})


def global_importance(model: ScoringModel, rows: Sequence[FeatureRow]) -> list[tuple[str, float]]:
    totals: dict[str, float] = dict.fromkeys(model.feature_names(), 0.0)
    for row in rows:
        for k, v in explain_model_prediction(model, row).items():
            totals[k] += abs(v)
    n = max(1, len(rows))
    return sorted(((k, v / n) for k, v in totals.items()), key=lambda kv: kv[1], reverse=True)
