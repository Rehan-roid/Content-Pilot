"""Sequential A/B testing so creators can peek at results safely.

Creators check thumbnail tests daily. Re-running a fixed-horizon z-test on
every peek inflates false positives, so this module provides:

* :class:`SequentialABTest` — mixture SPRT (mSPRT) with a normal mixing
  distribution; yields *always-valid* p-values that may be checked after
  every batch of impressions.
* :func:`wald_sprt` — classic Wald SPRT for a single rate (p0 vs p1).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass
class SequentialABTest:
    """mSPRT for the difference of two proportions (normal approximation).

    ``tau`` is the prior scale of plausible true differences (e.g. 0.01 for a
    one-point CTR change). The test stops when the always-valid p-value
    falls below ``alpha``.
    """

    alpha: float = 0.05
    tau: float = 0.01
    clicks_a: int = 0
    trials_a: int = 0
    clicks_b: int = 0
    trials_b: int = 0
    p_value: float = 1.0
    history: list[float] = field(default_factory=list)

    def update(self, clicks_a: int, trials_a: int, clicks_b: int, trials_b: int) -> float:
        """Add a batch of new observations and return the always-valid p-value."""
        self.clicks_a += clicks_a
        self.trials_a += trials_a
        self.clicks_b += clicks_b
        self.trials_b += trials_b
        if min(self.trials_a, self.trials_b) < 2:
            return self.p_value
        pa = self.clicks_a / self.trials_a
        pb = self.clicks_b / self.trials_b
        v = pa * (1 - pa) / self.trials_a + pb * (1 - pb) / self.trials_b
        if v <= 0:
            return self.p_value
        t2 = self.tau**2
        delta = pb - pa
        log_lr = 0.5 * math.log(v / (v + t2)) + (t2 * delta**2) / (2 * v * (v + t2))
        lr = math.exp(min(700.0, log_lr))
        self.p_value = min(self.p_value, 1.0 / lr) if lr > 0 else self.p_value
        self.history.append(self.p_value)
        return self.p_value

    @property
    def decided(self) -> bool:
        return self.p_value < self.alpha

    @property
    def leader(self) -> str | None:
        if not self.trials_a or not self.trials_b:
            return None
        pa = self.clicks_a / self.trials_a
        pb = self.clicks_b / self.trials_b
        return "B" if pb > pa else "A" if pa > pb else None

    def status(self) -> dict[str, object]:
        return {
            "p_value": round(self.p_value, 6),
            "decided": self.decided,
            "winner": self.leader if self.decided else None,
            "leader": self.leader,
            "trials": {"A": self.trials_a, "B": self.trials_b},
        }


@dataclass(frozen=True)
class SPRTResult:
    decision: str  # "accept_h1", "accept_h0" or "continue"
    log_likelihood_ratio: float
    n: int


def wald_sprt(
    outcomes: Iterable[int | bool], p0: float, p1: float, *, alpha: float = 0.05, beta: float = 0.2
) -> SPRTResult:
    """Wald SPRT for H0: rate = p0 vs H1: rate = p1 (p1 > p0)."""
    upper = math.log((1 - beta) / alpha)
    lower = math.log(beta / (1 - alpha))
    llr, n = 0.0, 0
    for o in outcomes:
        n += 1
        llr += math.log(p1 / p0) if o else math.log((1 - p1) / (1 - p0))
        if llr >= upper:
            return SPRTResult("accept_h1", llr, n)
        if llr <= lower:
            return SPRTResult("accept_h0", llr, n)
    return SPRTResult("continue", llr, n)
