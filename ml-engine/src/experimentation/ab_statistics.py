"""Fixed-horizon A/B statistics for title and thumbnail experiments.

Pure-Python implementations of the normal and Student-t distributions are
included so the backend does not need SciPy for a p-value.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass


# -- distributions -------------------------------------------------------------
def normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def normal_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation, |err| < 1.2e-9)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    lo = 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    if p > 1 - lo:
        return -normal_ppf(1 - p)
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    )


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1.0 + aa / c if abs(c) > 1e-30 else 1e-30
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1.0 + aa / c if abs(c) > 1e-30 else 1e-30
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def regularized_beta(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    ln_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    )
    if x < (a + 1) / (a + b + 2):
        return math.exp(ln_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(ln_front) * _betacf(b, a, 1 - x) / b


def t_sf_two_sided(t: float, df: float) -> float:
    """Two-sided p-value for a Student-t statistic."""
    return regularized_beta(df / 2.0, 0.5, df / (df + t * t))


# -- tests ------------------------------------------------------------------------
@dataclass(frozen=True)
class ABResult:
    metric: str
    rate_a: float
    rate_b: float
    absolute_lift: float
    relative_lift: float
    ci_low: float
    ci_high: float
    p_value: float
    significant: bool

    @property
    def winner(self) -> str | None:
        if not self.significant:
            return None
        return "B" if self.absolute_lift > 0 else "A"


def two_proportion_ztest(
    successes_a: int, trials_a: int, successes_b: int, trials_b: int, *, alpha: float = 0.05
) -> ABResult:
    """Compare click-through (or any rate) between variant A and B."""
    if min(trials_a, trials_b) <= 0:
        raise ValueError("each variant needs at least one trial")
    pa, pb = successes_a / trials_a, successes_b / trials_b
    pooled = (successes_a + successes_b) / (trials_a + trials_b)
    se_pooled = math.sqrt(max(1e-18, pooled * (1 - pooled) * (1 / trials_a + 1 / trials_b)))
    z = (pb - pa) / se_pooled
    p = 2 * (1 - normal_cdf(abs(z)))
    se = math.sqrt(max(1e-18, pa * (1 - pa) / trials_a + pb * (1 - pb) / trials_b))
    zc = normal_ppf(1 - alpha / 2)
    diff = pb - pa
    return ABResult(
        "rate",
        pa,
        pb,
        diff,
        diff / pa if pa > 0 else float("inf"),
        diff - zc * se,
        diff + zc * se,
        p,
        p < alpha,
    )


def welch_ttest(a: Sequence[float], b: Sequence[float], *, alpha: float = 0.05) -> ABResult:
    """Compare means (e.g. average view duration) with unequal variances."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        raise ValueError("each group needs at least two observations")
    ma, mb = sum(a) / na, sum(b) / nb
    va = sum((x - ma) ** 2 for x in a) / (na - 1)
    vb = sum((x - mb) ** 2 for x in b) / (nb - 1)
    se = math.sqrt(max(1e-18, va / na + vb / nb))
    t = (mb - ma) / se
    df = (va / na + vb / nb) ** 2 / max(
        1e-18, (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    )
    p = t_sf_two_sided(t, df)
    zc = normal_ppf(1 - alpha / 2)  # normal critical value; adequate for df > 30
    diff = mb - ma
    return ABResult(
        "mean",
        ma,
        mb,
        diff,
        diff / ma if ma else float("inf"),
        diff - zc * se,
        diff + zc * se,
        p,
        p < alpha,
    )


def bootstrap_mean_diff_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 11,
) -> tuple[float, float]:
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        sa = [a[rng.randrange(len(a))] for _ in a]
        sb = [b[rng.randrange(len(b))] for _ in b]
        diffs.append(sum(sb) / len(sb) - sum(sa) / len(sa))
    diffs.sort()
    lo = diffs[int(alpha / 2 * n_boot)]
    hi = diffs[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return lo, hi


def required_sample_size(
    baseline_rate: float, min_detectable_lift: float, *, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Impressions needed **per variant** to detect a relative lift in a rate."""
    p1 = baseline_rate
    p2 = baseline_rate * (1 + min_detectable_lift)
    if not (0 < p1 < 1 and 0 < p2 < 1):
        raise ValueError("rates must stay inside (0, 1)")
    za, zb = normal_ppf(1 - alpha / 2), normal_ppf(power)
    pbar = (p1 + p2) / 2
    num = (
        za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2
    return math.ceil(num / (p2 - p1) ** 2)
