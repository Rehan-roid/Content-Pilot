"""RPM range estimator for a niche, region and format.

The research doc asks for "RPM range (an estimate, shown as a range, sharper
once a creator connects their Analytics)". The prior table holds rough,
publicly discussed long-form ballparks in USD for a US audience; region and
format multipliers adjust it. When observed RPMs from the creator's own
Analytics are supplied the estimate shifts toward them and the range narrows
in proportion to how much data there is.

These numbers are directional. They must be shown as an estimated range,
never as a promise of earnings.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

# (low, typical, high) USD per 1,000 monetised views, US audience, long-form.
NICHE_RPM_USD: Mapping[str, tuple[float, float, float]] = {
    "finance": (8.0, 14.0, 30.0),
    "investing": (8.0, 14.0, 30.0),
    "real estate": (7.0, 12.0, 25.0),
    "crypto": (5.0, 9.0, 20.0),
    "business": (6.0, 11.0, 22.0),
    "marketing": (6.0, 11.0, 22.0),
    "tech": (4.0, 7.5, 15.0),
    "ai": (4.0, 7.5, 15.0),
    "coding": (4.0, 8.0, 16.0),
    "career": (4.0, 7.0, 14.0),
    "education": (3.0, 6.0, 12.0),
    "science": (2.5, 5.0, 10.0),
    "history": (2.5, 5.0, 9.0),
    "health": (3.0, 6.0, 11.0),
    "fitness": (2.5, 5.0, 10.0),
    "automotive": (3.0, 6.0, 12.0),
    "travel": (2.0, 4.0, 8.0),
    "food": (2.0, 4.0, 7.0),
    "beauty": (2.0, 4.0, 8.0),
    "fashion": (2.0, 4.0, 8.0),
    "news": (1.5, 3.0, 6.0),
    "politics": (1.5, 3.0, 6.0),
    "gaming": (1.0, 2.5, 5.0),
    "entertainment": (1.0, 2.5, 5.0),
    "vlog": (1.0, 2.5, 5.0),
    "comedy": (1.0, 2.0, 4.5),
    "music": (0.5, 1.5, 3.0),
    "kids": (0.5, 1.0, 2.5),
}
DEFAULT_RPM_USD = (1.5, 3.5, 7.0)

#: Audience-country multipliers relative to a US audience.
REGION_MULTIPLIER: Mapping[str, float] = {
    "US": 1.0,
    "CA": 0.85,
    "AU": 0.9,
    "GB": 0.8,
    "UK": 0.8,
    "DE": 0.75,
    "NZ": 0.75,
    "FR": 0.6,
    "JP": 0.55,
    "AE": 0.5,
    "SG": 0.55,
    "IN": 0.18,
    "PK": 0.12,
    "BD": 0.1,
    "BR": 0.25,
    "MX": 0.3,
    "ID": 0.15,
    "PH": 0.12,
    "NG": 0.1,
    "EG": 0.12,
}
DEFAULT_REGION_MULTIPLIER = 0.4
SHORTS_MULTIPLIER = 0.06


@dataclass(frozen=True)
class RPMEstimate:
    low: float
    mid: float
    high: float
    currency: str
    basis: str  # "niche prior" | "blended with your Analytics"
    matched_niche: str | None
    confidence: float

    @property
    def earning_signal(self) -> float:
        """0-1 position of ``mid`` on a log scale from $0.50 to $20 RPM."""
        lo, hi = math.log(0.5), math.log(20.0)
        return min(1.0, max(0.0, (math.log(max(1e-6, self.mid)) - lo) / (hi - lo)))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["earning_signal"] = round(self.earning_signal, 3)
        data["label"] = "estimate"
        return data


def match_niche(niche: str) -> str | None:
    text = f" {niche.lower()} "
    hits = [key for key in NICHE_RPM_USD if f" {key} " in text or key in text.split()]
    if not hits:
        hits = [key for key in NICHE_RPM_USD if key in text]
    return max(hits, key=lambda k: NICHE_RPM_USD[k][1]) if hits else None


def region_multiplier(region: str | Mapping[str, float]) -> float:
    """A single country code, or an audience mix like ``{"IN": 0.7, "US": 0.3}``."""
    if isinstance(region, str):
        return REGION_MULTIPLIER.get(region.upper(), DEFAULT_REGION_MULTIPLIER)
    total = sum(region.values()) or 1.0
    return sum(
        share / total * REGION_MULTIPLIER.get(code.upper(), DEFAULT_REGION_MULTIPLIER)
        for code, share in region.items()
    )


def estimate_rpm(
    niche: str,
    *,
    region: str | Mapping[str, float] = "US",
    shorts: bool = False,
    observed_rpms: Sequence[float] = (),
    prior_strength: float = 3.0,
) -> RPMEstimate:
    matched = match_niche(niche)
    lo, mid, hi = NICHE_RPM_USD.get(matched, DEFAULT_RPM_USD) if matched else DEFAULT_RPM_USD
    mult = region_multiplier(region) * (SHORTS_MULTIPLIER if shorts else 1.0)
    lo, mid, hi = lo * mult, mid * mult, hi * mult

    obs = [r for r in observed_rpms if r > 0]
    if not obs:
        conf = 0.35 if matched else 0.2
        return RPMEstimate(
            round(lo, 2), round(mid, 2), round(hi, 2), "USD", "niche prior", matched, conf
        )

    w = len(obs) / (len(obs) + prior_strength)
    post_mid = math.exp(w * math.log(statistics.median(obs)) + (1 - w) * math.log(mid))
    spread = 1.0 - 0.7 * w
    post_lo = post_mid * (lo / mid) ** spread
    post_hi = post_mid * (hi / mid) ** spread
    if len(obs) >= 3:
        post_lo = min(post_lo, min(obs))
        post_hi = max(post_hi, max(obs))
    return RPMEstimate(
        round(post_lo, 2),
        round(post_mid, 2),
        round(post_hi, 2),
        "USD",
        "blended with your Analytics",
        matched,
        round(0.35 + 0.6 * w, 3),
    )
